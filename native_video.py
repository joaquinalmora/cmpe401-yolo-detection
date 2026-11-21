"""Compile and run the bounded native Mac video demo with a fresh local receipt."""
import argparse
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time

from edge_benchmark import dump, outputs_dir, sha, tree_sha

ROOT = Path(__file__).resolve().parent


def stop(processes, identities):
    import psutil
    owned = []
    for process in processes:
        try:
            if process.create_time() == identities[process.pid]:
                process.terminate()
                owned.append(process)
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(owned, timeout=3)
    for process in alive:
        try:
            if process.create_time() == identities[process.pid]:
                process.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(alive, timeout=3)


def scoped_tree(root, identities):
    """Darwin parent-scoped discovery, matching the video supervisor's approach."""
    import psutil
    library = ctypes.CDLL('/usr/lib/libproc.dylib', use_errno=True)
    function = library.proc_listchildpids
    function.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    function.restype = ctypes.c_int
    tree, queue = [], [root]
    while queue:
        parent = queue.pop()
        try:
            if parent.pid in identities and parent.create_time() != identities[parent.pid]:
                continue
            identities.setdefault(parent.pid, parent.create_time())
            tree.append(parent)
            capacity = 16
            while True:
                buffer = (ctypes.c_int * capacity)()
                ctypes.set_errno(0)
                count = function(parent.pid, buffer, ctypes.sizeof(buffer))
                error = ctypes.get_errno()
                if count < 0 or error:
                    if not parent.is_running():
                        break
                    raise OSError(error, 'Owned child discovery failed')
                if count < capacity:
                    for pid in buffer[:count]:
                        try:
                            child = psutil.Process(pid)
                            if child.ppid() == parent.pid:
                                queue.append(child)
                        except psutil.NoSuchProcess:
                            pass
                    break
                capacity *= 2
                if capacity > 4096:
                    raise RuntimeError('Owned process inventory exceeded capacity')
        except psutil.NoSuchProcess:
            pass
    return tree


def bounded(command, output, deadline):
    import psutil
    identities = {}
    peak = 0
    status = 'complete'
    env = os.environ | dict(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2',
                            VECLIB_MAXIMUM_THREADS='2', CLANG_MODULE_CACHE_PATH=str(output / 'module-cache'), TMPDIR=str(output / 'tmp') + '/')
    (output / 'tmp').mkdir(exist_ok=True)
    with (output / 'run.log').open('a') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        root = psutil.Process(process.pid)
        identities[root.pid] = root.create_time()
        guard = subprocess.Popen(['caffeinate', '-i', '-w', str(process.pid)], stdout=log, stderr=log)
        try:
            while process.poll() is None:
                try:
                    tree = scoped_tree(root, identities)
                except psutil.NoSuchProcess:
                    break
                rss = 0
                for member in tree:
                    try:
                        identities.setdefault(member.pid, member.create_time())
                        rss += member.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                peak = max(peak, rss)
                if rss > 3_000_000_000 or time.monotonic() >= deadline:
                    status = 'memory_cap' if rss > 3_000_000_000 else 'timeout'
                    stop(tree, identities)
                    break
                time.sleep(0.1)
            process.wait()
        finally:
            survivors = []
            for pid in identities:
                try:
                    survivors.append(psutil.Process(pid))
                except psutil.NoSuchProcess:
                    pass
            stop(survivors, identities)
            guard.wait(timeout=5)
    return dict(status=status if status != 'complete' else 'complete' if process.returncode == 0 else 'failed',
                peak_rss_bytes=peak, returncode=process.returncode,
                processes=[dict(pid=pid, create_time=created) for pid, created in identities.items()])


def run(args):
    deadline = datetime.fromisoformat(args.deadline)
    if deadline.tzinfo is None or deadline <= datetime.now(timezone.utc):
        raise SystemExit('Supply a future timezone-aware --deadline')
    if not 0 < args.seconds <= 120 or not 0 < args.fps <= 60 or not 0 <= args.confidence <= 1:
        raise SystemExit('seconds must be in (0,120], fps in (0,60], confidence in [0,1]')
    if 'Confidential' in args.video.parts or args.model and 'Confidential' in args.model.parts:
        raise SystemExit('Confidential paths are excluded')
    video = args.video.resolve(strict=True)
    model = args.model.resolve(strict=True) if args.model else None
    source = ROOT / 'native/VideoDemo.swift'
    output = outputs_dir(args.output)
    activation = dict(created=datetime.now(timezone.utc).isoformat(), purpose='generated/demo operation only; no quality scoring',
                      video=dict(path=str(video), sha256=sha(video)), model=dict(path=str(model), sha256=tree_sha(model)[0]) if model else None,
                      source_sha256=sha(source), launcher_sha256=sha(__file__), seconds=args.seconds, fps=args.fps,
                      confidence=args.confidence, deadline=args.deadline, gross_seconds=180, rss_cap_bytes=3_000_000_000,
                      numerical_threads=2, model_mode='synthetic_fixture' if args.fixture else 'coreml_cpu_and_neural_engine')
    dump(output / 'activation-consumed.json', activation, exclusive=True)
    started = time.monotonic()
    stop_at = min(started + 180, started + (deadline - datetime.now(timezone.utc)).total_seconds())
    compile_result = bounded(['swiftc', str(source), '-o', str(output / 'yolo-video')], output, stop_at)
    receipt = dict(compile=compile_result, activation=activation, status=compile_result['status'])
    if compile_result['status'] == 'complete' and model and model.suffix != '.mlmodelc':
        compiled = output / 'compiled'
        compiled.mkdir()
        compiled_result = bounded(['xcrun', 'coremlcompiler', 'compile', str(model), str(compiled)], output, stop_at)
        receipt['coreml_compile'] = compiled_result
        receipt['status'] = compiled_result['status']
        model = compiled / (model.stem + '.mlmodelc')
    if receipt['status'] == 'complete':
        command = [str(output / 'yolo-video'), '--video', str(video), '--report', str(output / 'playback.json'),
                   '--seconds', str(args.seconds), '--fps', str(args.fps), '--confidence', str(args.confidence)]
        command += ['--fixture'] if args.fixture else ['--model', str(model)]
        command += ['--headless'] if args.headless else ['--capture', str(output / 'canvas.png')]
        result = bounded(command, output, stop_at)
        receipt |= dict(run=result, status=result['status'], command=command,
                        peak_rss_bytes=max(result['peak_rss_bytes'], compile_result['peak_rss_bytes'], receipt.get('coreml_compile', {}).get('peak_rss_bytes', 0)))
    else:
        receipt['peak_rss_bytes'] = max(compile_result['peak_rss_bytes'], receipt.get('coreml_compile', {}).get('peak_rss_bytes', 0))
    receipt['elapsed_seconds'] = time.monotonic() - started
    receipt['inputs_unchanged'] = sha(video) == activation['video']['sha256'] and sha(source) == activation['source_sha256'] and (args.model is None or tree_sha(args.model.resolve())[0] == activation['model']['sha256'])
    if not receipt['inputs_unchanged']:
        receipt['status'] = 'input_changed'
    dump(output / 'receipt.json', receipt, exclusive=True)
    print(json.dumps(dict(status=receipt['status'], output=str(output), peak_rss_bytes=receipt['peak_rss_bytes'])))
    return 0 if receipt['status'] == 'complete' else 1


if __name__ == '__main__':
    import sys
    if sys.argv[1:2] == ['compare']:
        from native.comparison import run as run_comparison
        raise SystemExit(run_comparison(sys.argv[2:]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--fixture', action='store_true')
    mode.add_argument('--model', type=Path)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--deadline', required=True)
    parser.add_argument('--seconds', type=float, default=30)
    parser.add_argument('--fps', type=float, default=30)
    parser.add_argument('--confidence', type=float, default=0.25)
    raise SystemExit(run(parser.parse_args()))
