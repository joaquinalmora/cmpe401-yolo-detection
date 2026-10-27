"""Edge-deployment benchmark: export frozen YOLO weights and measure accuracy, latency and memory.

plan  -> binds checkpoints, validation images/labels, source and environment.
run   -> single-use activation; each scheduled step runs in a fresh supervised worker
         with per-step time, gross time and sampled process-tree RSS caps.
worker -> one step: copy checkpoint, export, validate, time, record backend evidence.
Protocol: docs/edge-deployment-study-20261027.md. Never reads training or test images.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
FORMATS = {'T32': 'pytorch', 'T32-mt': 'pytorch', 'O32': 'onnx', 'C16-cpu': 'coreml', 'C16-ne': 'coreml',
           'C8-ne': 'coreml'}
COMPUTE_UNITS = {'C16-cpu': 'CPU_ONLY', 'C16-ne': 'CPU_AND_NE', 'C8-ne': 'CPU_AND_NE'}
MODES = ['full', 'latency', 'latency_rect', 'historical_val']
PACKAGES = ['ultralytics', 'torch', 'numpy', 'onnx', 'onnxruntime', 'onnxslim', 'coremltools', 'scikit-learn', 'psutil']
FAITHFUL = dict(max_box_abs_px=0.05, max_score_abs=1e-4, map50_95=5e-4)
HISTORICAL = dict(batch=2, rect=True, conf=0.001, iou=0.7, max_det=902)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def tree_sha(path):
    """SHA256 over relative paths and contents; a file hashes as itself."""
    path = Path(path)
    if path.is_file():
        return sha(path), path.stat().st_size
    digest, size = hashlib.sha256(), 0
    for item in sorted(p for p in path.rglob('*') if p.is_file()):
        digest.update(str(item.relative_to(path)).encode() + b'\0' + sha(item).encode())
        size += item.stat().st_size
    return digest.hexdigest(), size


def dump(path, value, exclusive=False):
    text = json.dumps(value, indent=1, default=lambda v: v.item()) + '\n'
    if exclusive:
        with Path(path).open('x') as stream:
            stream.write(text)
    else:
        temporary = Path(path).with_suffix('.tmp')
        temporary.write_text(text)
        temporary.replace(path)


def outputs_dir(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT / 'outputs') or 'Confidential' in path.parts:
        raise SystemExit('Outputs must be under outputs/')
    path.mkdir(parents=True, exist_ok=False)
    return path


def plan(args):
    config = json.loads(Path(args.config).read_text())
    for step in config['schedule']:
        if step['configuration'] not in FORMATS or step['mode'] not in MODES or step['resolution'] not in config['checkpoints']:
            raise SystemExit('Unknown schedule step: %s' % step)
    for key, checkpoint in config['checkpoints'].items():
        if sha(checkpoint['path']) != checkpoint['sha256']:
            raise SystemExit('Checkpoint %s differs from its declared SHA256' % key)
    data = config['data']
    base = Path(data['path'])
    images = sorted((base / data['val']).iterdir())
    val_images = [dict(image=str(p), sha256=sha(p), label=str(label), label_sha256=sha(label))
                  for p in images
                  for label in [base / data['val'].replace('images', 'labels', 1) / (p.stem + '.txt')]]
    output = outputs_dir(args.output)
    value = dict(config=config, created=datetime.now(timezone.utc).isoformat(),
                 checkpoints=config['checkpoints'], source_sha256=sha(__file__),
                 environment=dict(python=platform.python_version(), macos=platform.mac_ver()[0],
                                  packages={p: metadata.version(p) for p in PACKAGES}),
                 data=dict(yaml=dict(path=str(base), train=data['train'], val=data['val'], names=data['names']),
                           val_images=val_images))
    dump(output / 'plan.json', value, exclusive=True)
    print(json.dumps(dict(status='planned', output=str(output), steps=len(config['schedule']))))


def verify(plan_value):
    if sha(__file__) != plan_value['source_sha256']:
        raise SystemExit('Runner source changed after planning')
    for key, checkpoint in plan_value['checkpoints'].items():
        if sha(checkpoint['path']) != checkpoint['sha256']:
            raise SystemExit('Checkpoint %s changed after planning' % key)
    for row in plan_value['data']['val_images']:
        if sha(row['image']) != row['sha256'] or sha(row['label']) != row['label_sha256']:
            raise SystemExit('Validation file changed after planning: ' + row['image'])
    for package, version in plan_value['environment']['packages'].items():
        if metadata.version(package) != version:
            raise SystemExit('Package %s changed after planning' % package)


def supervise(job_path, job_dir, limits, step_deadline, gross_deadline):
    import psutil
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false',
               YOLO_CONFIG_DIR=str(job_dir / 'settings'), MPLCONFIGDIR=str(job_dir / 'mplconfig'))
    process = subprocess.Popen([sys.executable, '-B', __file__, 'worker', '--job', str(job_path)],
                               stdout=(job_dir / 'worker.log').open('w'), stderr=subprocess.STDOUT, env=env)
    root = psutil.Process(process.pid)
    identities = {process.pid: root.create_time()}
    peak, by_phase, status = 0, {}, None
    while process.poll() is None:
        try:
            tree = [root] + root.children(recursive=True)
        except psutil.NoSuchProcess:
            break
        rss = 0
        for member in tree:
            try:
                identities.setdefault(member.pid, member.create_time())
                rss += member.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        phase = (job_dir / 'phase').read_text() if (job_dir / 'phase').exists() else 'start'
        peak, by_phase[phase] = max(peak, rss), max(by_phase.get(phase, 0), rss)
        now = time.monotonic()
        status = ('memory_cap' if rss > limits['rss_bytes'] else 'gross_cap' if now > gross_deadline
                  else 'timeout' if now > step_deadline else None)
        if status:
            stop_tree(tree)
            break
        time.sleep(limits['sample_seconds'])
    process.wait()
    for pid, created in identities.items():  # descendants that outlived the worker
        try:
            survivor = psutil.Process(pid)
            if survivor.create_time() == created:
                stop_tree([survivor])
        except psutil.NoSuchProcess:
            pass
    if status is None:
        status = 'complete' if process.returncode == 0 and (job_dir / 'result.json').exists() else 'failed'
    return status, peak, by_phase, [dict(pid=p, create_time=c) for p, c in identities.items()]


def stop_tree(tree):
    import psutil
    for member in tree:
        try:
            member.terminate()
        except psutil.NoSuchProcess:
            pass
    gone, alive = psutil.wait_procs(tree, timeout=5)
    for member in alive:
        member.kill()
    psutil.wait_procs(alive, timeout=5)


def run(args):
    plan_dir = Path(args.plan).resolve()
    plan_value = json.loads((plan_dir / 'plan.json').read_text())
    deadline = datetime.fromisoformat(args.deadline)
    if deadline.tzinfo is None or deadline <= datetime.now(timezone.utc):
        raise SystemExit('A future, timezone-aware deadline is required')
    verify(plan_value)
    config = plan_value['config']
    limits = config['limits']
    try:
        with (plan_dir / 'activation.json').open('x') as stream:  # single use, never reset
            stream.write(json.dumps(dict(activated=datetime.now(timezone.utc).isoformat(), output=args.output)) + '\n')
    except FileExistsError:
        raise SystemExit('This plan\'s activation is already consumed; make a new reviewed plan instead')
    output = outputs_dir(args.output)
    data_yaml = output / 'data.yaml'
    import yaml
    data_yaml.write_text(yaml.safe_dump(plan_value['data']['yaml']))
    start = time.monotonic()
    gross_deadline = min(start + limits['gross_seconds'],
                         start + (deadline - datetime.now(timezone.utc)).total_seconds())
    images = [row['image'] for row in plan_value['data']['val_images']]
    rows, processes, status = [], [], 'complete'
    steps = ([dict(resolution=config['gate']['resolution'], configuration='T32', mode='historical_val', gate=True)]
             if config.get('gate') else []) + config['schedule']
    gate_result = None
    for number, step in enumerate(steps):
        row = dict(step=number, resolution=step['resolution'], configuration=step['configuration'], mode=step['mode'])
        if status != 'complete':
            if not step.get('gate'):
                rows.append(row | dict(status='unattempted'))
            continue
        job_dir = output / ('%02d-%s-%s-%s' % (number, step['resolution'], step['configuration'], step['mode']))
        job_dir.mkdir()
        job = dict(step=step, checkpoint=plan_value['checkpoints'][step['resolution']], imgsz=int(step['resolution']),
                   data_yaml=str(data_yaml), images=images, validation=config['validation'],
                   latency=config['latency'], raw_images=config['raw_images'], job_dir=str(job_dir))
        dump(job_dir / 'job.json', job)
        if number:
            time.sleep(config['cooldown_seconds'])
        now = time.monotonic()
        step_status, peak, by_phase, identities = supervise(job_dir / 'job.json', job_dir, limits,
                                                            now + limits['configuration_seconds'], gross_deadline)
        processes += identities
        result = json.loads((job_dir / 'result.json').read_text()) if step_status == 'complete' else {}
        row |= result | dict(status=step_status, peak_rss_bytes=peak, peak_rss_by_phase=by_phase)
        if step_status == 'failed':
            row['error'] = ((job_dir / 'worker.log').read_text().strip().splitlines() or ['no output'])[-1]
        if step_status == 'gross_cap':
            status = 'gross_cap'
        if step.get('gate'):
            gate = config['gate']
            value = row.get('validation', {}).get('map50_95')
            gate_result = row | dict(expected=gate['expected'], tolerance=gate['tolerance'],
                                     settings=HISTORICAL, passed=value is not None and abs(value - gate['expected']) <= gate['tolerance'])
            if not gate_result['passed']:
                status = 'gate_failed'
            continue
        rows.append(row)
    compare_raw(rows, output)
    unchanged = all(sha(c['path']) == c['sha256'] for c in plan_value['checkpoints'].values())
    dump(output / 'results.json', dict(status=status, plan_sha256=sha(plan_dir / 'plan.json'), gate=gate_result,
                                       rows=rows, processes=processes, checkpoints_unchanged=unchanged,
                                       elapsed_seconds=time.monotonic() - start), exclusive=True)
    print(json.dumps(dict(status=status, rows=len(rows), output=str(output))))


def compare_raw(rows, output):
    """Raw pre-NMS agreement of each exported backend with T32 at the same resolution."""
    import numpy as np
    for row in rows:
        if row['status'] != 'complete' or row['mode'] != 'full' or FORMATS[row['configuration']] == 'pytorch':
            continue
        reference = next((r for r in rows if r['resolution'] == row['resolution'] and r['configuration'] == 'T32'
                          and r['mode'] == 'full' and r['status'] == 'complete'), None)
        if reference is None:
            row['raw_agreement'] = None
            continue
        a, b = np.load(reference['raw_outputs']), np.load(row['raw_outputs'])
        boxes = np.abs(a[:, :4] - b[:, :4]).max(axis=1)  # per anchor, over the four coordinates
        confident = a[:, 4:].max(axis=1) >= 0.25  # anchors the reference would keep at predict confidence
        row['raw_agreement'] = dict(images=int(a.shape[0]), max_box_abs_px=float(boxes.max()),
                                    p99_box_abs_px=float(np.percentile(boxes, 99)),
                                    confident_anchors=int(confident.sum()),
                                    max_box_abs_px_confident=float(boxes[confident].max()) if confident.any() else None,
                                    max_score_abs=float(np.abs(a[:, 4:] - b[:, 4:]).max()))
        if row['configuration'] == 'O32':
            difference = abs(row['validation']['map50_95'] - reference['validation']['map50_95'])
            row['faithful'] = (row['raw_agreement']['max_box_abs_px'] <= FAITHFUL['max_box_abs_px'] and
                               row['raw_agreement']['max_score_abs'] <= FAITHFUL['max_score_abs'] and
                               difference <= FAITHFUL['map50_95'])


# ---------------------------------------------------------------- worker side

def phase(job_dir, name):
    (Path(job_dir) / 'phase').write_text(name)


def worker(args):
    job = json.loads(Path(args.job).read_text())
    step, job_dir = job['step'], Path(job['job_dir'])
    configuration = step['configuration']
    limited = configuration != 'T32-mt'
    if limited:
        os.environ.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', VECLIB_MAXIMUM_THREADS='2')
    import socket

    def offline(*a, **k):
        raise RuntimeError('Network disabled in benchmark worker')
    socket.socket.connect = offline
    import torch
    if limited:
        torch.set_num_threads(2)
        torch.set_num_interop_threads(2)
    backend = dict(format=FORMATS[configuration])
    install_backend_controls(configuration, backend)
    from ultralytics import YOLO

    phase(job_dir, 'copy')
    weights = job_dir / 'model.pt'
    shutil.copyfile(job['checkpoint']['path'], weights)
    if sha(weights) != job['checkpoint']['sha256']:
        raise SystemExit('Copied checkpoint differs')
    result = dict(backend=backend)
    model_path = weights
    if backend['format'] != 'pytorch':
        phase(job_dir, 'export')
        began = time.perf_counter()
        options = dict(format=backend['format'], imgsz=job['imgsz'], batch=1, dynamic=False, nms=False, device='cpu')
        if backend['format'] == 'onnx':
            options['simplify'] = True
        else:
            options['quantize'] = 8 if configuration == 'C8-ne' else 16
        model_path = Path(YOLO(str(weights)).export(**options))
        result['export_seconds'] = time.perf_counter() - began
        digest, size = tree_sha(model_path)
        result['artifact'] = dict(path=str(model_path), sha256=digest, bytes=size, export_options=options)
        if backend['format'] == 'onnx':
            import onnx
            result['artifact']['opset'] = [dict(domain=o.domain, version=o.version) for o in onnx.load(str(model_path)).opset_import]
    mode = step['mode']
    if mode in ('full', 'historical_val'):
        phase(job_dir, 'validation')
        result['validation'] = validate(model_path, job, historical=mode == 'historical_val')
    if mode in ('full', 'latency', 'latency_rect'):
        phase(job_dir, 'latency')
        result['latency'] = latency(model_path, job, rect=mode == 'latency_rect')
    if mode == 'full':
        phase(job_dir, 'raw')
        raw = raw_outputs(model_path, job)
        import numpy as np
        np.save(job_dir / 'raw.npy', raw)
        result['raw_outputs'] = str(job_dir / 'raw.npy')
    if backend['format'] == 'coreml':
        backend['compute_plan'] = compute_plan(model_path, COMPUTE_UNITS[configuration])
    backend['torch_threads'] = torch.get_num_threads()
    phase(job_dir, 'done')
    dump(job_dir / 'result.json', result)


def install_backend_controls(configuration, backend):
    """Force the protocol's execution settings; Ultralytics does not expose them."""
    if FORMATS[configuration] == 'onnx':
        import onnxruntime
        original = onnxruntime.InferenceSession

        def session(path, sess_options=None, providers=None, **kwargs):
            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads, options.inter_op_num_threads = 2, 1
            created = original(path, options, providers=['CPUExecutionProvider'])
            backend.update(onnxruntime_version=onnxruntime.__version__, session_providers=created.get_providers(),
                           onnxruntime_threads=created.get_session_options().intra_op_num_threads,
                           graph_optimization_level=str(created.get_session_options().graph_optimization_level))
            return created
        onnxruntime.InferenceSession = session
    if FORMATS[configuration] == 'coreml':
        import coremltools as ct
        original = ct.models.MLModel
        unit = COMPUTE_UNITS[configuration]

        def mlmodel(path, *a, compute_units=None, **kwargs):
            loaded = original(path, *a, compute_units=getattr(ct.ComputeUnit, unit), **kwargs)
            backend.update(coremltools_version=ct.__version__, compute_units=loaded.compute_unit.name)
            return loaded
        ct.models.MLModel = mlmodel


def validate(model_path, job, historical):
    from ultralytics import YOLO
    settings = HISTORICAL if historical else job['validation']
    model = YOLO(str(model_path), task='detect')
    resolved = {}

    def enforce(validator):
        validator.args.max_det = settings['max_det']
        resolved['max_det'] = validator.args.max_det
        restore_threads(job)  # Ultralytics select_device resets torch threads during setup

    def count(validator):
        resolved['images'] = validator.seen
    model.add_callback('on_val_batch_start', enforce)
    model.add_callback('on_val_end', count)
    options = dict(data=job['data_yaml'], imgsz=job['imgsz'], batch=settings['batch'], conf=settings['conf'],
                   iou=settings['iou'], device='cpu', workers=0, plots=False, save_json=False, verbose=False,
                   project=str(Path(job['job_dir']) / 'val'), name='run')
    if not historical:
        options['rect'] = settings['rect']
    began = time.perf_counter()
    metrics = model.val(**options)
    return dict(map50_95=float(metrics.box.map), map50=float(metrics.box.map50), images=resolved['images'],
                settings=settings, max_det_resolved=resolved.get('max_det'), seconds=time.perf_counter() - began)


def latency(model_path, job, rect):
    from ultralytics import YOLO
    import torch
    spec = job['latency']
    images = job['images'][:spec['images']]
    options = dict(imgsz=job['imgsz'], conf=spec['conf'], iou=spec['iou'], max_det=spec['max_det'], device='cpu',
                   rect=rect, verbose=False)
    began = time.perf_counter()
    model = YOLO(str(model_path), task='detect')
    load = time.perf_counter() - began
    began = time.perf_counter()
    model.predict(images[0], **options)
    first = time.perf_counter() - began
    restore_threads(job)  # as the historical latency method did after its setup call
    for _ in range(spec['warmups']):
        model.predict(images[0], **options)
    timings, inference = [], []
    for _ in range(spec['passes']):
        for image in images:
            began = time.perf_counter()
            result = model.predict(image, **options)
            timings.append((time.perf_counter() - began) * 1000)
            inference.append(result[0].speed['inference'])
    ordered = sorted(timings)
    return dict(timings_ms=timings, inference_ms=inference, median_ms=statistics.median(timings),
                mean_ms=statistics.fmean(timings), p90_ms=ordered[int(.9 * (len(ordered) - 1))],
                p99_ms=ordered[int(.99 * (len(ordered) - 1))], inference_median_ms=statistics.median(inference),
                load_seconds=load, first_predict_seconds=first, rect=rect, torch_threads=torch.get_num_threads())


def restore_threads(job):
    if job['step']['configuration'] != 'T32-mt':
        import torch
        torch.set_num_threads(2)


def raw_outputs(model_path, job):
    """Pre-NMS outputs on identical letterboxed square tensors."""
    import cv2
    import numpy as np
    import torch
    from ultralytics.data.augment import LetterBox
    from ultralytics.nn.autobackend import AutoBackend
    backend = AutoBackend(str(model_path), device=torch.device('cpu'))
    outputs = []
    for image in job['images'][:job['raw_images']]:
        boxed = LetterBox(new_shape=(job['imgsz'], job['imgsz']), auto=False)(image=cv2.imread(image))
        tensor = torch.from_numpy(np.ascontiguousarray(boxed[..., ::-1].transpose(2, 0, 1))).float()[None] / 255
        output = backend(tensor)
        output = output[0] if isinstance(output, (list, tuple)) else output
        outputs.append(np.asarray(output.detach().numpy() if hasattr(output, 'detach') else output, dtype='float32')[0])
    return np.stack(outputs)


def compute_plan(model_path, unit):
    """Per-operation preferred devices from Core ML's compute plan, or the error that prevented it."""
    import collections
    import coremltools as ct
    from coremltools.models.compute_plan import MLComputePlan
    try:
        loaded = ct.models.MLModel(str(model_path))  # keep alive: its compiled copy is deleted with it
        compiled = loaded.get_compiled_model_path()
        plan_value = MLComputePlan.load_from_path(path=compiled, compute_units=getattr(ct.ComputeUnit, unit))
        devices = collections.Counter()
        for function in plan_value.model_structure.program.functions.values():
            for operation in function.block.operations:
                usage = plan_value.get_compute_device_usage_for_mlprogram_operation(operation)
                devices[type(usage.preferred_compute_device).__name__ if usage else 'none'] += 1
        return dict(available=True, preferred_device_counts=dict(devices))
    except Exception as error:  # evidence collection only; the row's measurements stand without it
        return dict(available=False, error='%s: %s' % (type(error).__name__, error))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    command = commands.add_parser('plan')
    command.add_argument('--config', required=True)
    command.add_argument('--output', required=True)
    command = commands.add_parser('run')
    command.add_argument('--plan', required=True)
    command.add_argument('--output', required=True)
    command.add_argument('--deadline', required=True)
    command = commands.add_parser('worker')
    command.add_argument('--job', required=True)
    args = parser.parse_args()
    {'plan': plan, 'run': run, 'worker': worker}[args.command](args)


if __name__ == '__main__':
    main()
