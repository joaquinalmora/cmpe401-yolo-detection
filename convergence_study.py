"""Prepare a fixed development-only forty-epoch horizon study; never activate implicitly."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone, timedelta
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
COURSE = ROOT.parent
PROTOCOL = ROOT / 'docs/convergence-study-20261023.md'
SCOPE = 'yolo-trainval-forty-epoch-horizon-v1'
PRETRAINED_SHA = '0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1'
CAP = 72000
QA_DEBIT = 1800
REPORT_RESERVE = 900
STAGE_CAPS = {'640': 54000, '320': 15300}
LIMIT = 3000000000


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def bindings(values):
    for name, expected in values.items():
        if digest(name) != expected:
            raise ValueError('Frozen source/input changed: ' + name)


def scoped():
    sys.path.insert(0, str(COURSE / 'video-clarification/src'))
    from clarify_video import scoped_supervision
    return scoped_supervision


def versions():
    return {distribution.metadata['Name']: distribution.version for distribution in importlib.metadata.distributions()}


def verify_endpoints(output, epochs, endpoints, train_count, val_images, synthetic):
    """Reconstruct fixed endpoint differences from same-pass JSON, without model calls."""
    result = load(output / 'result.json')
    if (result['status'] != 'complete' or result['synthetic_only'] is not synthetic
            or result['completed_epochs'] != epochs or result['endpoint_epochs'] != endpoints
            or result['train_threads'] != 2 or result['effective_workers'] != 0
            or result['train_images'] != train_count or result['val_images'] != len(val_images)
            or result['additional_validation_passes'] != 0 or result['test_dev_accessed'] is not False):
        raise ValueError('Complete fixed trajectory/settings evidence required')
    history, training = result['validation_history'], result['epoch_history']
    if len(history) != epochs or len(training) != epochs:
        raise ValueError('Every planned train/validation epoch must be retained')
    for epoch, (validation, train) in enumerate(zip(history, training, strict=True), 1):
        expected = dict(max_det=902, conf=.001, iou=.7, split='val')
        if (validation['epoch'] != epoch or train['epoch'] != epoch
                or any(validation[key] != value for key, value in expected.items())
                or train['actual_settings'] != expected or validation['seen_images'] != len(val_images)
                or not validation['full_precision_metrics']
                or not validation['validation_losses'] or not train['train_losses'] or not train['learning_rates']
                or not all(math.isfinite(value) for value in validation['full_precision_metrics'].values())
                or not all(math.isfinite(value) for value in validation['validation_losses'].values())
                or not all(math.isfinite(value) for value in train['train_losses'].values())
                or not all(math.isfinite(value) for value in train['learning_rates'].values())):
            raise ValueError('Actual epoch, metric contract, counts or finite histories differ')
    names = {'validation-history.json'}
    for epoch in endpoints:
        names.update([f'endpoint-{epoch:02}.pt', f'validation-{epoch:02}.json', f'validation-{epoch:02}.jsonl'])
        if load(output / f'validation-{epoch:02}.json') != history[epoch - 1]:
            raise ValueError('Endpoint metrics differ from exact numbered history')
        seen = []
        with (output / f'validation-{epoch:02}.jsonl').open() as stream:
            for line in stream:
                record = json.loads(line)
                seen.append(record['image'])
        if len(seen) != len(val_images) or set(seen) != set(val_images):
            raise ValueError('Exact validation image membership required at each endpoint')
    if set(result['artifact_sha256']) != names:
        raise ValueError('All and only fixed endpoint/history artifact hashes required')
    bindings({str(output / name): expected for name, expected in result['artifact_sha256'].items()})
    first, last = (history[epoch - 1]['full_precision_metrics'] for epoch in endpoints)
    differences = {name: last[name] - first[name] for name in first if name != 'fitness'}
    return dict(status='verified', endpoint_epochs=endpoints, within_trajectory_differences=differences,
                primary_mAP50_95_difference=differences['metrics/mAP50-95(B)'],
                model_calls=0, additional_validation_passes=0, test_dev_accessed=False)


def inventory(data_root):
    data_root = Path(data_root).resolve()
    if not data_root.is_relative_to(ROOT):
        raise ValueError('Dataset must remain under the implementation project')
    rows, counts = [], {}
    for split in ['train', 'val']:
        image_directory, label_directory = data_root / 'images' / split, data_root / 'labels' / split
        if any(path.is_symlink() or not path.is_dir() for path in [image_directory, label_directory]):
            raise ValueError('Ordinary local TRAIN/val split directories required')
        images = sorted(image_directory.iterdir())
        labels = sorted(label_directory.iterdir())
        if any(path.suffix.lower() not in {'.jpg', '.jpeg', '.png'} for path in images):
            raise ValueError('Unexpected TRAIN/val image entry')
        expected_labels = {image.stem + '.txt' for image in images}
        if {path.name for path in labels} != expected_labels:
            raise ValueError('Exact image/label membership required; unmatched labels refused')
        counts[split] = len(images)
        for image in images:
            label = data_root / 'labels' / split / (image.stem + '.txt')
            for path in [image, label]:
                if path.is_symlink() or not path.is_file():
                    raise ValueError('Local ordinary TRAIN/val image and label required: ' + str(path))
                rows.append(dict(split=split, path=str(path), bytes=path.stat().st_size, sha256=digest(path)))
    return dict(data_root=str(data_root), counts=counts, files=rows, test_dev_included=False)


def check_inventory(value):
    current = inventory(value['data_root'])
    if current != value:
        raise ValueError('Frozen TRAIN/val inventory changed')


def copy_dataset_view(source_inventory, destination):
    """Copy only bound raw files; source label caches and image repair writes stay isolated."""
    if destination.exists() or not destination.is_relative_to(ROOT / 'outputs'):
        raise ValueError('Fresh private dataset view beneath implementation outputs required')
    check_inventory(source_inventory)
    required_bytes = sum(row['bytes'] for row in source_inventory['files'])
    if shutil.disk_usage(destination.parent).free < required_bytes + 5000000000:
        raise RuntimeError('Insufficient space for copied inputs plus five-GB reserve')
    source_root = Path(source_inventory['data_root'])
    destination.mkdir(parents=True)
    for row in source_inventory['files']:
        source = Path(row['path'])
        target = destination / source.relative_to(source_root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if digest(target) != row['sha256'] or target.stat().st_size != row['bytes']:
            raise ValueError('Copied input bytes differ from frozen source')
    view = inventory(destination)
    expected = [(str(Path(row['path']).relative_to(source_root)), row['bytes'], row['sha256']) for row in source_inventory['files']]
    observed = [(str(Path(row['path']).relative_to(destination)), row['bytes'], row['sha256']) for row in view['files']]
    if expected != observed or source_inventory['counts'] != view['counts']:
        raise ValueError('Raw/view membership or bytes differ')
    check_inventory(source_inventory)
    return view


def check_prepared_inventories(prepared):
    check_inventory(load(prepared / 'inventory.json'))
    check_inventory(load(prepared / 'view-inventory.json'))


def prepare(output):
    import yaml
    if output.exists() or not output.is_relative_to(ROOT / 'outputs'):
        raise ValueError('Fresh implementation output required')
    data_root = ROOT / 'data/VisDrone'
    data_inventory = inventory(data_root)
    if data_inventory['counts'] != {'train': 6471, 'val': 548}:
        raise ValueError('Complete original TRAIN/val membership required; no replacement')
    checkpoint = ROOT / 'yolo11n.pt'
    if digest(checkpoint) != PRETRAINED_SHA:
        raise ValueError('Original pretrained checkpoint differs')
    original_data = yaml.safe_load((ROOT / 'data/visdrone.yaml').read_text())
    source_paths = [Path(__file__), PROTOCOL, ROOT / 'tests/e2e_convergence_study.py',
                    ROOT / 'configs/baseline.yaml', ROOT / 'configs/resolution320.yaml',
                    ROOT / 'requirements.lock.txt', ROOT / 'data/visdrone.yaml',
                    COURSE / 'video-clarification/src/clarify_video/scoped_supervision.py']
    library = Path(importlib.metadata.distribution('ultralytics').locate_file('ultralytics'))
    source_paths.extend(sorted(path for path in library.rglob('*.py') if 'Confidential' not in path.parts))
    source_hashes = {str(path): digest(path) for path in source_paths}
    output.mkdir(parents=True)
    view_inventory = copy_dataset_view(data_inventory, output / 'dataset')
    dataset = dict(path=view_inventory['data_root'], train='images/train', val='images/val', names=original_data['names'])
    (output / 'data.yaml').write_text(yaml.safe_dump(dataset, sort_keys=False))
    save(output / 'inventory.json', data_inventory)
    save(output / 'view-inventory.json', view_inventory)
    recipes = {}
    for resolution, filename in [('640', 'baseline'), ('320', 'resolution320')]:
        recipe = yaml.safe_load((ROOT / 'configs' / (filename + '.yaml')).read_text())
        recipe.update(model=str(checkpoint), data=str(output / 'data.yaml'), epochs=40,
                      imgsz=int(resolution), batch=2, nbs=2, device='cpu', workers=1,
                      seed=401, max_det=902, conf=.001, iou=.7, split='val',
                      project=str(output), name=resolution, exist_ok=False, resume=False,
                      save=True, save_period=-1, plots=False, cache=False, patience=100,
                      val=True, pretrained=True)
        path = output / f'{resolution}.yaml'
        path.write_text(yaml.safe_dump(recipe, sort_keys=False))
        recipes[resolution] = dict(path=str(path), sha256=digest(path))
    manifest = dict(scope=SCOPE, status='prepared_not_activated', project_root=str(ROOT),
                    source_sha256=source_hashes, input_sha256={str(checkpoint): PRETRAINED_SHA,
                    str(output / 'data.yaml'): digest(output / 'data.yaml'),
                    str(output / 'inventory.json'): digest(output / 'inventory.json'),
                    str(output / 'view-inventory.json'): digest(output / 'view-inventory.json')},
                    dataset_view_mode='copied_images_and_labels_private_cache',
                    recipes=recipes, versions=versions(), python=sys.version.split()[0],
                    seconds_cap=CAP, setup_QA_debit_seconds=QA_DEBIT, report_reserve_seconds=REPORT_RESERVE,
                    stage_seconds_cap=STAGE_CAPS, cpu_threads=2, sampled_memory_bytes=LIMIT,
                    effective_workers=0, requested_workers=1, epochs=40, endpoints=[20, 40],
                    original_pretrained_sha256=PRETRAINED_SHA, activation_required=True,
                    current_future_window_required=True, automatic_resume=False,
                    test_dev_accessed=False, final_candidate_changed=False,
                    primary='epoch40_minus_epoch20_within_each_fresh_40epoch_trajectory')
    save(output / 'manifest.json', manifest)
    save(output / 'source-freeze.json', dict(manifest_sha256=digest(output / 'manifest.json'),
                                           source_sha256=source_hashes, activation_consumed=False))
    return manifest


def check_activation(manifest, activation, manifest_sha):
    now = datetime.now(timezone.utc)
    authorized = datetime.fromisoformat(activation['authorized_at'])
    expires = datetime.fromisoformat(activation['expires_at'])
    if (activation['authorized'] is not True or activation['scope'] != SCOPE
            or activation['manifest_sha256'] != manifest_sha
            or authorized.tzinfo is None or expires.tzinfo is None
            or not 0 <= (now - authorized).total_seconds() <= 3600
            or not now < expires or (expires - now).total_seconds() < manifest['seconds_cap']
            or activation['seconds_cap'] != manifest['seconds_cap']
            or activation['cpu_threads'] != 2 or activation['sampled_memory_bytes'] != LIMIT
            or not activation['user_instruction'].strip()):
        raise ValueError('Fresh activation with a current full twenty-hour laptop window required')


def stage(output, recipe, seconds, ledger, python, expiry, scenario=None):
    """YOLO-owned stage using accepted scoped identity/capture/cleanup primitives."""
    import psutil
    supervisor = scoped()
    if output.exists() or not output.is_relative_to(ROOT / 'outputs'):
        raise ValueError('Fresh YOLO stage output required')
    if scenario and recipe['mode'] != 'probe':
        raise ValueError('Failure injection is process-QA only')
    bindings(recipe['source_sha256'])
    state, plan = load(ledger / 'state.json'), load(ledger / 'plan.json')
    if state['active_stage'] is not None or state['plan_sha256'] != digest(ledger / 'plan.json'):
        raise ValueError('Ledger binding or active stage differs')
    if abs(state['charged_seconds'] - sum(row['seconds'] for row in state['receipts'])) > 1e-6:
        raise ValueError('Immutable ledger arithmetic differs')
    window = min(seconds, plan['seconds_cap'] - state['charged_seconds'], expiry - time.time())
    if window <= .1:
        raise ValueError('No remaining immutable stage cap/deadline')
    output.mkdir(parents=True)
    cfg = dict(recipe, seconds_cap=window, mode=recipe['mode'],
               min_free_disk_bytes=2**63 if recipe.get('scenario') == 'disk' else 5000000000)
    save(output / 'config.json', cfg)
    launch = dict(supervisor_pid=os.getpid(), supervisor_created=psutil.Process().create_time(),
                  config_sha256=digest(output / 'config.json'))
    state['active_stage'] = launch
    save(ledger / 'state.json', state)
    began = time.monotonic()
    process, owned, cleanup = None, {}, None
    reason, error, peak = None, None, 0
    interrupted = False
    def stop(*unused):
        nonlocal interrupted
        interrupted = True
    previous = {number: signal.getsignal(number) for number in [signal.SIGTERM, signal.SIGINT]}
    for number in previous:
        signal.signal(number, stop)
    env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
               VECLIB_MAXIMUM_THREADS='2', NUMEXPR_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1',
               YOLO_AUTOINSTALL='false', YOLO_OFFLINE='true', YOLO_CONFIG_DIR=str(output / 'settings'),
               MPLCONFIGDIR=str(output / 'mplconfig'))
    try:
        with (output / 'worker.log').open('w') as log:
            process = subprocess.Popen([str(python), '-B', str(Path(__file__).resolve()), '--worker',
                                        '--output', str(output), '--stop-at', str(time.time() + window)],
                                       cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, start_new_session=True)
            if scenario == 'identity_error':
                raise PermissionError('synthetic_initial_identity_error')
            record = supervisor.identity(psutil.Process(process.pid))
            owned[(record['pid'], record['created'])] = record
            launch.update(worker_pid=process.pid, worker_created=record['created'])
            save(output / 'launch.json', launch)
            reserve = min(5., window / 3)
            while process.poll() is None:
                supervisor.capture(owned, output)
                rss = 0
                for member in owned.values():
                    if supervisor.alive(member):
                        try:
                            rss += psutil.Process(member['pid']).memory_info().rss
                        except psutil.NoSuchProcess:
                            pass
                peak = max(peak, rss)
                if scenario == 'watcher_error':
                    raise RuntimeError('synthetic_watcher_error')
                if interrupted:
                    reason = 'controller_signal'
                elif rss > LIMIT:
                    reason = 'sampled_memory_limit'
                elif time.monotonic() - began >= window - reserve:
                    reason = 'stage_cap_or_deadline'
                save(output / 'progress.json', dict(elapsed_seconds=time.monotonic() - began,
                     peak_tree_rss_bytes=peak, owned_identity_count=len(owned)))
                if reason:
                    break
                time.sleep(.05)
            if reason is None and process.poll() is not None and any(supervisor.alive(item) for item in owned.values() if item['pid'] != process.pid):
                reason = 'owned_child_survived_worker'
    except Exception as failure:
        reason = 'supervisor_exception'
        error = dict(type=type(failure).__name__, reason=str(failure))
    finally:
        try:
            if process is not None:
                cleanup = supervisor.cleanup(process, owned, output, max(.2, min(5., window - (time.monotonic() - began))))
                process.poll()
        finally:
            for number, handler in previous.items():
                signal.signal(number, handler)
    result = load(output / 'result.json') if (output / 'result.json').exists() else None
    complete = process is not None and process.returncode == 0 and reason is None and cleanup['clean'] and result is not None and result['status'] == 'complete'
    receipt = dict(status='complete' if complete else 'execution_incomplete',
                   returncode=process.returncode if process is not None else None,
                   reason=reason, error=error, seconds=time.monotonic() - began,
                   peak_tree_rss_bytes=peak, cleanup=cleanup, config_sha256=digest(output / 'config.json'))
    save(output / 'control.json', receipt)
    state['receipts'].append(dict(kind='stage', output=str(output), seconds=receipt['seconds']))
    state.update(active_stage=None, status='idle' if complete else 'failed',
                 charged_seconds=sum(row['seconds'] for row in state['receipts']))
    save(ledger / 'state.json', state)
    return receipt


def new_ledger(output, cap, debit):
    ledger = output / 'ledger'
    ledger.mkdir()
    save(ledger / 'plan.json', dict(seconds_cap=cap))
    save(ledger / 'state.json', dict(status='idle', active_stage=None,
         plan_sha256=digest(ledger / 'plan.json'), charged_seconds=debit,
         receipts=[dict(kind='conservative_setup_QA', seconds=debit)]))
    return ledger


def run(prepared, activation_path):
    import psutil
    if not prepared.is_relative_to(ROOT / 'outputs'):
        raise ValueError('Prepared study must remain beneath implementation outputs')
    manifest = load(prepared / 'manifest.json')
    fixed = dict(scope=SCOPE, project_root=str(ROOT), seconds_cap=CAP,
                 setup_QA_debit_seconds=QA_DEBIT, report_reserve_seconds=REPORT_RESERVE,
                 stage_seconds_cap=STAGE_CAPS, epochs=40, endpoints=[20, 40],
                 cpu_threads=2, sampled_memory_bytes=LIMIT, automatic_resume=False,
                 dataset_view_mode='copied_images_and_labels_private_cache')
    if any(manifest[key] != value for key, value in fixed.items()):
        raise ValueError('Frozen forty-epoch family differs')
    activation = load(activation_path)
    check_activation(manifest, activation, digest(prepared / 'manifest.json'))
    if (prepared / 'activation-consumed.json').exists() or (prepared / 'ledger').exists():
        raise ValueError('Consumed activation or existing ledger; no resume/reset')
    bindings({**manifest['source_sha256'], **manifest['input_sha256']})
    for recipe in manifest['recipes'].values():
        bindings({recipe['path']: recipe['sha256']})
    if manifest['versions'] != versions() or manifest['python'] != sys.version.split()[0]:
        raise ValueError('Frozen runtime differs')
    check_prepared_inventories(prepared)
    view_root = Path(load(prepared / 'view-inventory.json')['data_root'])
    if any((view_root / 'labels' / (split + '.cache')).exists() for split in ['train', 'val']):
        raise ValueError('Private study label caches must be absent before first activation')
    supervisor = scoped()
    supervisor.child_identities(supervisor.identity(psutil.Process()))
    lock_paths = [COURSE / 'outputs/phase2-pilots-20261015/compute.lock',
                  COURSE / 'time-series-benchmark/outputs/forda-study-training.lock',
                  COURSE / 'time-series-benchmark/outputs/forda-pooling-training.lock']
    handles = []
    guard = None
    ending = dict(status='execution_incomplete', test_dev_accessed=False, final_candidate_changed=False,
                  automatic_resume=False, stages={}, cached_endpoint_verification={})
    began = time.monotonic()
    try:
        for path in lock_paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = path.open('a')
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            handles.append(handle)
        save(prepared / 'activation-consumed.json', activation)
        ledger = new_ledger(prepared, CAP, QA_DEBIT)
        guard = subprocess.Popen(['/usr/bin/caffeinate', '-i', '-w', str(os.getpid())])
        guard_identity = supervisor.identity(psutil.Process(guard.pid))
        save(prepared / 'sleep-guard.json', guard_identity)
        expiry = datetime.fromisoformat(activation['expires_at']).timestamp() - REPORT_RESERVE
        for resolution in ['640', '320']:
            bindings({**manifest['source_sha256'], **manifest['input_sha256']})
            recipe = dict(mode='scientific', prepared=str(prepared), resolution=resolution,
                          manifest_sha256=digest(prepared / 'manifest.json'),
                          activation_sha256=digest(prepared / 'activation-consumed.json'),
                          source_sha256=manifest['source_sha256'])
            receipt = stage(prepared / resolution, recipe, STAGE_CAPS[resolution], ledger,
                            ROOT / '.venv/bin/python', expiry)
            ending['stages'][resolution] = receipt
            bindings({**manifest['source_sha256'], **manifest['input_sha256']})
            check_prepared_inventories(prepared)
            if receipt['status'] != 'complete':
                break
            inventory_value = load(prepared / 'view-inventory.json')
            val_directory = Path(inventory_value['data_root']) / 'images/val'
            val_images = [row['path'] for row in inventory_value['files'] if Path(row['path']).parent == val_directory]
            ending['cached_endpoint_verification'][resolution] = verify_endpoints(
                prepared / resolution, 40, [20, 40], 6471, val_images, False)
        else:
            ending['status'] = 'complete'
    except Exception as failure:
        ending['failure'] = dict(type=type(failure).__name__, reason=str(failure))
    finally:
        if guard is not None and guard.poll() is None:
            if not supervisor.alive(guard_identity):
                raise RuntimeError('Sleep guard identity unresolved; refuse stale PID signal')
            guard.terminate()
            guard.wait(timeout=3)
        for handle in handles:
            handle.close()
    if (prepared / 'ledger/state.json').exists():
        state = load(prepared / 'ledger/state.json')
        stage_seconds = sum(row['seconds'] for row in state['receipts'] if row['kind'] == 'stage')
        overhead = max(REPORT_RESERVE, time.monotonic() - began - stage_seconds)
        state['receipts'].append(dict(kind='controller_and_reporting', seconds=overhead))
        state['charged_seconds'] = sum(row['seconds'] for row in state['receipts'])
        save(prepared / 'ledger/state.json', state)
        ending['charged_seconds'] = state['charged_seconds']
        if state['charged_seconds'] > CAP or time.time() > datetime.fromisoformat(activation['expires_at']).timestamp():
            ending['status'] = 'execution_incomplete'
    save(prepared / 'ending.json', ending)
    return ending


def worker(output, stop_at):
    cfg = load(output / 'config.json')
    bindings(cfg['source_sha256'])
    def check_disk():
        if shutil.disk_usage(output).free < cfg['min_free_disk_bytes']:
            raise RuntimeError('Five-GB free-space reserve reached')
    check_disk()
    for unused in range(100):
        if (output / 'launch.json').exists():
            break
        time.sleep(.02)
    launch = load(output / 'launch.json')
    if launch['worker_pid'] != os.getpid() or launch['supervisor_pid'] != os.getppid() or launch['config_sha256'] != digest(output / 'config.json'):
        raise ValueError('Worker launch/config identity differs')
    if cfg['mode'] == 'probe':
        if cfg['scenario'] == 'cleanup_forced':
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if cfg['scenario'] in ['timeout', 'cleanup_forced']:
            while True:
                time.sleep(.05)
        save(output / 'result.json', dict(status='complete', synthetic_only=True))
        return
    if cfg['mode'] == 'scientific':
        prepared = Path(cfg['prepared'])
        if digest(prepared / 'manifest.json') != cfg['manifest_sha256'] or digest(prepared / 'activation-consumed.json') != cfg['activation_sha256']:
            raise ValueError('Scientific activation binding differs')
        manifest = load(prepared / 'manifest.json')
        bindings(manifest['input_sha256'])
        check_prepared_inventories(prepared)
        if versions() != manifest['versions']:
            raise ValueError('Training runtime differs')
        import yaml
        recipe_record = manifest['recipes'][cfg['resolution']]
        bindings({recipe_record['path']: recipe_record['sha256']})
        config = yaml.safe_load(Path(recipe_record['path']).read_text())
        endpoints, synthetic = [20, 40], False
        if digest(config['model']) != PRETRAINED_SHA:
            raise ValueError('Original pretrained checkpoint differs')
    elif cfg['mode'] == 'tiny':
        config, endpoints, synthetic = cfg['training_config'], [1, 2], True
    else:
        raise ValueError('Unknown worker scope')
    stopped = False
    def stop(*unused):
        nonlocal stopped
        stopped = True
    for number in [signal.SIGTERM, signal.SIGINT]:
        signal.signal(number, stop)
    def check():
        if stopped or time.time() >= stop_at:
            raise InterruptedError('owned_stop_or_stage_deadline')
        check_disk()
    def deny_network(event, args):
        if event in ['socket.connect', 'socket.bind']:
            raise PermissionError('Offline local training only')
    sys.addaudithook(deny_network)
    import torch
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    state = dict(completed_epochs=0, validation_history=[], epoch_history=[], endpoint_epochs=[],
                 synthetic_only=synthetic, pretrained_weights_loaded=not synthetic,
                 additional_validation_passes=0, test_dev_accessed=False)
    active_epoch = 0
    def settings(args):
        return dict(max_det=args.max_det, conf=args.conf, iou=args.iou, split=args.split)
    def constrain(args):
        args.max_det, args.conf, args.iou, args.split = 902, .001, .7, 'val'
    class FixedValidator(DetectionValidator):
        def __call__(self, trainer=None, model=None, **kwargs):
            nonlocal active_epoch
            if trainer is None:
                raise ValueError('Additional standalone validation forbidden')
            check()
            active_epoch = trainer.epoch + 1
            constrain(trainer.args)
            constrain(self.args)
            self.endpoint_stream = None
            if active_epoch in endpoints:
                self.endpoint_stream = (output / f'validation-{active_epoch:02}.jsonl').open('x')
            try:
                return super().__call__(trainer=trainer, model=model, **kwargs)
            finally:
                if self.endpoint_stream is not None:
                    self.endpoint_stream.close()
        def update_metrics(self, preds, batch):
            check()
            if self.args.max_det != 902 or self.args.conf != .001 or self.args.iou != .7:
                raise ValueError('Actual validation metric contract changed')
            if self.endpoint_stream is not None:
                for index, prediction in enumerate(preds):
                    target = self._prepare_batch(index, batch)
                    record = dict(image=str(target['im_file']), image_shape=list(target['ori_shape']),
                                  evaluation_shape=list(target['imgsz']),
                                  predictions={key: value.detach().cpu().tolist() for key, value in prediction.items()},
                                  target_boxes=target['bboxes'].detach().cpu().tolist(),
                                  target_classes=target['cls'].detach().cpu().tolist(),
                                  coordinate_scope='letterboxed evaluation-grid xyxy; same arrays used by validator')
                    self.endpoint_stream.write(json.dumps(record, allow_nan=False) + '\n')
            super().update_metrics(preds, batch)
        def get_stats(self):
            values = super().get_stats()
            full_precision = {key: float(value) for key, value in self.metrics.results_dict.items()}
            evidence = dict(epoch=active_epoch, **settings(self.args), full_precision_metrics=full_precision,
                            per_class_ap=self.metrics.box.all_ap.tolist(),
                            ap_class_index=self.metrics.box.ap_class_index.tolist(),
                            seen_images=self.seen,
                            validation_losses={key: float(value.detach().cpu()) / len(self.dataloader) for key, value in self.loss.items()})
            state['validation_history'].append(evidence)
            save(output / 'validation-history.json', state['validation_history'])
            if active_epoch in endpoints:
                save(output / f'validation-{active_epoch:02}.json', evidence)
            return values
    class FixedTrainer(DetectionTrainer):
        def get_validator(self):
            constrain(self.args)
            return FixedValidator(self.test_loader, save_dir=self.save_dir, args=deepcopy(self.args), _callbacks=self.callbacks)
        def validate(self):
            constrain(self.args)
            constrain(self.validator.args)
            return super().validate()
        def _handle_nan_recovery(self, epoch):
            if not torch.isfinite(self.loss) or not math.isfinite(float(self.fitness)):
                raise ValueError('Nonfinite loss/fitness; no automatic recovery or recipe change')
            return False
        def save_model(self):
            epoch = self.epoch + 1
            if epoch in endpoints:
                checkpoint = dict(epoch=self.epoch, epoch_number=epoch,
                    model=None, ema=deepcopy(self.ema.ema).float(), updates=self.ema.updates,
                    optimizer=deepcopy(self.optimizer.state_dict()), scaler=self.scaler.state_dict(),
                    scheduler=self.scheduler.state_dict(), train_args=vars(self.args),
                    train_metrics=state['validation_history'][-1],
                    purpose='fixed numbered TRAIN/val horizon endpoint; not selected best/final candidate')
                torch.save(checkpoint, output / f'endpoint-{epoch:02}.pt')
                self.last = output / f'endpoint-{epoch:02}.pt'
                state['endpoint_epochs'].append(epoch)
            return True
        def final_eval(self):
            pass  # Each epoch was already validated; no extra best-checkpoint pass or stripping.
    def start(trainer):
        torch.set_num_threads(2)
        state.update(train_threads=torch.get_num_threads(), requested_workers=config['workers'],
                     effective_workers=trainer.train_loader.num_workers,
                     train_images=len(trainer.train_loader.dataset), val_images=len(trainer.test_loader.dataset))
        if state['effective_workers'] != 0:
            raise ValueError('Historical effective CPU worker count differs')
        if not synthetic:
            check_prepared_inventories(prepared)
            if state['train_images'] != 6471 or state['val_images'] != 548:
                raise ValueError('Loader dropped a frozen input; no replacement or partial cohort')
        save(output / 'worker-state.json', state)
    def batch(trainer):
        check()
        if trainer.batch_size != 2 or trainer.args.nbs != 2:
            raise ValueError('Batch/accumulation recipe changed')
    def epoch(trainer):
        state['completed_epochs'] = trainer.epoch + 1
        state['epoch_history'].append(dict(epoch=trainer.epoch + 1,
             learning_rates={key: float(value) for key, value in trainer.lr.items()},
             train_losses={key: float(value) for key, value in trainer.label_loss_items(trainer.tloss).items()},
             actual_settings=settings(trainer.args)))
        save(output / 'worker-state.json', state)
    check()
    model = YOLO(config['model'])
    model.add_callback('on_train_start', start)
    model.add_callback('on_train_batch_end', batch)
    model.add_callback('on_model_save', epoch)
    config.update(project=str(output), name='training', exist_ok=False, save_period=-1)
    model.train(trainer=FixedTrainer, **config)
    if state['completed_epochs'] != config['epochs'] or state['endpoint_epochs'] != endpoints:
        raise ValueError('Incomplete fixed trajectory or missing numbered endpoints')
    state.update(status='complete', result_scope='synthetic acceptance only' if synthetic else SCOPE,
                 artifact_sha256={path.name: digest(path) for path in output.iterdir()
                                  if path.name.startswith(('endpoint-', 'validation-')) and path.is_file()})
    save(output / 'result.json', state)


def fixture(output, scenario):
    output.mkdir(parents=True, exist_ok=False)
    if scenario.startswith('activation_'):
        synthetic = output / 'synthetic-not-a-study'
        synthetic.mkdir()
        manifest = dict(scope=SCOPE, project_root=str(ROOT), seconds_cap=CAP,
                        setup_QA_debit_seconds=QA_DEBIT, report_reserve_seconds=REPORT_RESERVE,
                        stage_seconds_cap=STAGE_CAPS, epochs=40, endpoints=[20, 40],
                        cpu_threads=2, sampled_memory_bytes=LIMIT, automatic_resume=False,
                        dataset_view_mode='copied_images_and_labels_private_cache')
        save(synthetic / 'manifest.json', manifest)
        now = datetime.now(timezone.utc)
        activation = dict(authorized=True, scope=SCOPE, manifest_sha256=digest(synthetic / 'manifest.json'),
                          authorized_at=now.isoformat(), expires_at=(now + timedelta(seconds=CAP + 60)).isoformat(),
                          seconds_cap=CAP, cpu_threads=2, sampled_memory_bytes=LIMIT,
                          user_instruction='SYNTHETIC REFUSAL TEST ONLY; not a real study authorization')
        if scenario == 'activation_expired':
            activation['expires_at'] = (now - timedelta(seconds=1)).isoformat()
        elif scenario == 'activation_cap':
            activation['seconds_cap'] -= 1
        else:
            save(synthetic / 'activation-consumed.json', dict(synthetic_consumed_sentinel=True))
        save(synthetic / 'synthetic-activation.json', activation)
        refused = False
        try:
            run(synthetic, synthetic / 'synthetic-activation.json')
        except ValueError:
            refused = True
        result = dict(status='refused_before_worker' if refused else 'unsafe_activation_accepted',
                      synthetic_only=True, real_models_loaded=False, test_dev_accessed=False,
                      owned_processes_ended=True, ledger_reconciled=True, forced_cleanup=False)
        save(output / 'fixture-receipt.json', result)
        return result
    if scenario.startswith('inventory_'):
        data = output / 'synthetic-inventory'
        for split in ['train', 'val']:
            (data / 'images' / split).mkdir(parents=True)
            (data / 'labels' / split).mkdir(parents=True)
            (data / 'images' / split / 'one.png').write_bytes(b'synthetic image bytes, never decoded')
            (data / 'labels' / split / 'one.txt').write_text('0 0.5 0.5 0.2 0.2\n')
        before = inventory(data)
        if scenario == 'inventory_add_label':
            (data / 'labels/train/extra.txt').write_text('0 0.5 0.5 0.2 0.2\n')
        elif scenario == 'inventory_add_image':
            (data / 'images/train/extra.png').write_bytes(b'synthetic extra image')
            (data / 'labels/train/extra.txt').write_text('0 0.5 0.5 0.2 0.2\n')
        elif scenario == 'inventory_missing_label':
            (data / 'labels/train/one.txt').unlink()
        elif scenario == 'inventory_symlink':
            (data / 'labels/train/one.txt').unlink()
            (data / 'labels/train/one.txt').symlink_to(data / 'labels/val/one.txt')
        refused = False
        try:
            check_inventory(before)
        except ValueError:
            refused = True
        result = dict(status='refused_before_worker' if refused else 'unsafe_inventory_accepted',
                      synthetic_only=True, real_models_loaded=False, test_dev_accessed=False,
                      owned_processes_ended=True, ledger_reconciled=True, forced_cleanup=False)
        save(output / 'fixture-receipt.json', result)
        return result
    ledger = new_ledger(output, 10., 0.)
    source = output / 'bound-source.txt'
    source.write_text('synthetic immutable source\n')
    recipe = dict(mode='probe', scenario=scenario, source_sha256={str(source): digest(source)})
    if scenario == 'source_changed':
        source.write_text('changed\n')
    state = load(ledger / 'state.json')
    if scenario == 'cap':
        state['charged_seconds'] = 10.
        state['receipts'] = [dict(kind='consumed', seconds=10.)]
        save(ledger / 'state.json', state)
    destination = output / 'stage'
    if scenario == 'replay':
        destination.mkdir()
    status, forced = 'refused_before_worker', False
    try:
        receipt = stage(destination, recipe, .9 if scenario in ['timeout', 'cleanup_forced'] else 5., ledger,
                        sys.executable, time.time() - 1 if scenario == 'deadline' else time.time() + 10,
                        scenario if scenario in ['watcher_error', 'identity_error'] else None)
        status = receipt['status']
        forced = receipt['cleanup']['forced']
    except ValueError:
        if scenario not in ['source_changed', 'cap', 'deadline', 'replay']:
            raise
    supervisor = scoped()
    identities = load(destination / 'owned-processes.json') if (destination / 'owned-processes.json').exists() else []
    state = load(ledger / 'state.json')
    result = dict(status=status, synthetic_only=True, real_models_loaded=False, test_dev_accessed=False,
                  owned_processes_ended=not any(supervisor.alive(item) for item in identities),
                  ledger_reconciled=abs(state['charged_seconds'] - sum(row['seconds'] for row in state['receipts'])) < 1e-6,
                  forced_cleanup=forced)
    save(output / 'fixture-receipt.json', result)
    return result


def tiny_train(output):
    output.mkdir(parents=True, exist_ok=False)
    import yaml
    from PIL import Image
    data = output / 'synthetic-data'
    for split in ['train', 'val']:
        for index in range(4):
            images, labels = data / 'images' / split, data / 'labels' / split
            images.mkdir(parents=True, exist_ok=True)
            labels.mkdir(parents=True, exist_ok=True)
            Image.new('RGB', (64, 64), (20 + index * 30, 80, 130)).save(images / f'{index}.png')
            (labels / f'{index}.txt').write_text('0 0.5 0.5 0.25 0.25\n')
    dataset = dict(path=str(data), train='images/train', val='images/val', names={0: 'synthetic'})
    (output / 'data.yaml').write_text(yaml.safe_dump(dataset))
    config = yaml.safe_load((ROOT / 'configs/baseline.yaml').read_text())
    config.update(model='yolo11n.yaml', data=str(output / 'data.yaml'), epochs=2, imgsz=64,
                  batch=2, nbs=2, workers=1, pretrained=False, amp=False, val=True,
                  max_det=902, conf=.001, iou=.7, seed=401, plots=False, patience=100,
                  mosaic=0., mixup=0., cutmix=0., copy_paste=0., scale=0., translate=0.,
                  hsv_h=0., hsv_s=0., hsv_v=0., fliplr=0.)
    recipe = dict(mode='tiny', training_config=config, source_sha256={str(Path(__file__)): digest(__file__)})
    ledger = new_ledger(output, 180., 0.)
    global_lock = COURSE / 'outputs/phase2-pilots-20261015/compute.lock'
    with global_lock.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = stage(output / 'stage', recipe, 150., ledger, sys.executable, time.time() + 170.)
    save(output / 'tiny-receipt.json', receipt)
    if receipt['status'] != 'complete':
        raise RuntimeError('Synthetic actual training failed; inspect worker.log')
    verified = verify_endpoints(output / 'stage', 2, [1, 2], 4,
                                [str(data / 'images/val' / f'{index}.png') for index in range(4)], True)
    save(output / 'cached-endpoint-verification.json', verified)
    return receipt


def view_fixture(output):
    output.mkdir(parents=True, exist_ok=False)
    source = output / 'synthetic-source'
    cache_bytes = b'pre-existing synthetic source label cache; must never be loaded or changed'
    for split in ['train', 'val']:
        (source / 'images' / split).mkdir(parents=True)
        (source / 'labels' / split).mkdir(parents=True)
        (source / 'images' / split / 'one.png').write_bytes(b'synthetic image bytes; no model decode')
        (source / 'labels' / split / 'one.txt').write_text('0 0.5 0.5 0.2 0.2\n')
        (source / 'labels' / (split + '.cache')).write_bytes(cache_bytes)
    raw = inventory(source)
    view = copy_dataset_view(raw, output / 'dataset')
    view_root = Path(view['data_root'])
    caches_absent = all(not (view_root / 'labels' / (split + '.cache')).exists() for split in ['train', 'val'])
    equal = True
    copied = True
    for row in raw['files']:
        old = Path(row['path'])
        new = view_root / old.relative_to(source)
        equal &= new.read_bytes() == old.read_bytes()
        copied &= new.stat().st_ino != old.stat().st_ino
    import yaml
    (output / 'data.yaml').write_text(yaml.safe_dump(dict(path=str(view_root), train='images/train', val='images/val', names={0: 'synthetic'})))
    (view_root / 'labels/train.cache').write_bytes(b'new study-owned label cache')
    check_inventory(view)
    (view_root / 'labels/train/one.txt').write_text('1 0.5 0.5 0.2 0.2\n')
    refused = False
    try:
        check_inventory(view)
    except ValueError:
        refused = True
    original_unchanged = inventory(source) == raw
    result = dict(original_caches_unchanged=all((source / 'labels' / (split + '.cache')).read_bytes() == cache_bytes for split in ['train', 'val']),
                  view_caches_initially_absent=caches_absent, all_files_copied_not_linked=copied,
                  raw_view_bytes_equal=equal, view_mutation_refused=refused,
                  original_files_unchanged=original_unchanged,
                  dataset_yaml_points_to_view=yaml.safe_load((output / 'data.yaml').read_text())['path'] == str(view_root),
                  synthetic_only=True, real_models_loaded=False)
    save(output / 'view-receipt.json', result)
    return result


def main():
    if '--worker' in sys.argv:
        parser = argparse.ArgumentParser()
        parser.add_argument('--worker', action='store_true')
        parser.add_argument('--output', type=Path, required=True)
        parser.add_argument('--stop-at', type=float, required=True)
        args = parser.parse_args()
        worker(args.output.resolve(), args.stop_at)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('prepare')
    p.add_argument('--output', type=Path, required=True)
    p = commands.add_parser('run')
    p.add_argument('--prepared', type=Path, required=True)
    p.add_argument('--activation', type=Path, required=True)
    p = commands.add_parser('fixture')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--scenario', choices=['complete', 'timeout', 'watcher_error', 'identity_error',
                                         'source_changed', 'cleanup_forced', 'disk', 'cap', 'deadline', 'replay',
                                         'activation_expired', 'activation_cap', 'activation_replay',
                                         'inventory_add_label', 'inventory_add_image', 'inventory_missing_label', 'inventory_symlink'], required=True)
    p = commands.add_parser('tiny-train')
    p.add_argument('--output', type=Path, required=True)
    p = commands.add_parser('view-fixture')
    p.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        result = prepare(args.output.resolve())
        print(json.dumps(dict(status=result['status'], manifest=str(args.output.resolve() / 'manifest.json'), activation_consumed=False), indent=2))
    elif args.command == 'run':
        print(json.dumps(run(args.prepared.resolve(), args.activation.resolve()), indent=2))
    elif args.command == 'fixture':
        print(json.dumps(fixture(args.output.resolve(), args.scenario), indent=2))
    elif args.command == 'view-fixture':
        print(json.dumps(view_fixture(args.output.resolve()), indent=2))
    else:
        print(json.dumps(tiny_train(args.output.resolve()), indent=2))


if __name__ == '__main__':
    main()
