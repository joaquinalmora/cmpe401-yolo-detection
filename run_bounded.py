"""Local CPU YOLO training with a supervised process group and fixed bounds."""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def worker(out):
    # Block network at the Python boundary, in addition to local-only inputs.
    import socket
    def offline(*args, **kwargs):
        raise RuntimeError('Network disabled for bounded local training')
    socket.socket.connect = offline
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer
    config = json.loads((out / 'resolved-config.json').read_text())
    state = {'completed_epochs': 0, 'partial_epoch': False, 'batches': 0,
             'versions': {'python': platform.python_version(), 'torch': str(torch.__version__), 'ultralytics': ultralytics.__version__}}
    requested = False
    def request_stop(signum, frame):
        nonlocal requested
        requested = True
    signal.signal(signal.SIGUSR1, request_stop)
    def persist():
        write(out / 'worker-state.json', state)
    class BoundedTrainer(DetectionTrainer):
        def final_eval(self):
            # Retain optimizer/scaler in last/best; full validation already ran each epoch.
            pass
    def start(trainer):
        torch.set_num_threads(2)
        torch.set_num_interop_threads(2)
        state['train_threads'] = torch.get_num_threads()
        persist()
    def batch(trainer):
        state['batches'] += 1
        if requested:
            trainer.stop = True
            state['partial_epoch'] = True
            persist()
    def epoch(trainer):
        if not state['partial_epoch']:
            state['completed_epochs'] = trainer.epoch + 1
        persist()
    model = YOLO(config['model'])
    model.add_callback('on_train_start', start)
    model.add_callback('on_train_batch_end', batch)
    model.add_callback('on_model_save', epoch)
    persist()
    model.train(trainer=BoundedTrainer, **config)
    state['returned'] = True
    persist()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--deadline', required=True, help='Absolute ISO8601 with UTC offset')
    p.add_argument('--seconds', required=True, type=float)
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = p.parse_args()
    out = Path(args.output).resolve()
    if args.worker:
        worker(out)
        return
    deadline = dt.datetime.fromisoformat(args.deadline)
    if deadline.tzinfo is None:
        p.error('deadline requires timezone offset')
    seconds = min(args.seconds, deadline.timestamp() - time.time())
    if seconds <= 0:
        p.error('deadline is in the past or seconds is nonpositive')
    if out.exists():
        p.error(f'refusing existing output: {out}')
    import yaml
    source = Path(args.config).resolve()
    config = yaml.safe_load(source.read_text())
    checkpoint = ROOT / config['model']
    if checkpoint.resolve() != ROOT / 'yolo11n.pt' or not checkpoint.is_file():
        p.error('requires existing local yolo11n.pt; downloads forbidden')
    data_source = ROOT / config['data']
    data = yaml.safe_load(data_source.read_text())
    if 'download' in data:
        p.error('dataset download hooks forbidden')
    expected_checkpoint = json.loads((ROOT / 'reports/setup-receipt.json').read_text())['smoke']['source_checkpoint']['sha256']
    if digest(checkpoint) != expected_checkpoint:
        p.error('local pretrained checkpoint differs from setup receipt')
    data_root = Path(data['path'])
    if not data_root.exists() and data_source.parent.is_relative_to(ROOT / 'data'):
        # Dataset YAML moved with the project; the adjacent prepared split is canonical.
        data_root = data_source.parent
    if not data_root.is_absolute():
        data_root = (data_source.parent / data_root).resolve()
    # A dedicated train/val YAML excludes test-dev entirely.
    dataset = {'path': str(data_root), 'train': data['train'], 'val': data['val'], 'names': data['names']}
    for split in ('train', 'val'):
        location = data_root / dataset[split]
        if not location.exists() or '://' in str(location):
            p.error(f'missing local {split} data: {location}')
    out.mkdir(parents=True)
    (out / 'settings/Ultralytics').mkdir(parents=True)
    (out / 'mplconfig').mkdir()
    (out / 'data.yaml').write_text(yaml.safe_dump(dataset))
    config.update(model=str(checkpoint), data=str(out / 'data.yaml'), device='cpu', workers=1,
                  project=str(out), name='train', exist_ok=False, save=True, save_period=-1,
                  plots=False, resume=False, cache=False)
    write(out / 'resolved-config.json', config)
    receipt = {'status': 'running', 'command': sys.argv, 'deadline': args.deadline,
               'seconds_cap': seconds, 'rss_limit_bytes': 3_000_000_000,
               'test_dev_scored': False, 'checkpoint_matches_setup_receipt': True,
               'source_config': str(source), 'source_config_sha256': digest(source),
               'dataset_yaml_sha256': digest(data_source), 'source_checkpoint_sha256': digest(checkpoint),
               'runner_sha256': digest(Path(__file__)), 'peak_tree_rss_bytes': 0,
               'started': dt.datetime.now(dt.timezone.utc).isoformat()}
    write(out / 'receipt.json', receipt)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
               VECLIB_MAXIMUM_THREADS='2', NUMEXPR_NUM_THREADS='2', YOLO_AUTOINSTALL='false',
               YOLO_OFFLINE='true', YOLO_CONFIG_DIR=str(out / 'settings'), MPLCONFIGDIR=str(out / 'mplconfig'),
               PYTHONDONTWRITEBYTECODE='1')
    import psutil
    end = time.monotonic() + seconds
    reason = None
    graceful = False
    def stop(signum, frame):
        nonlocal reason
        reason = 'interrupted'
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with (out / 'training.log').open('w') as log:
        process = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()), '--worker',
            '--config', str(source), '--output', str(out), '--deadline', args.deadline,
            '--seconds', str(seconds)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        while process.poll() is None:
            try:
                tree = [psutil.Process(process.pid)]
                tree += tree[0].children(recursive=True)
                rss = sum(member.memory_info().rss for member in tree if member.is_running())
            except psutil.NoSuchProcess:
                rss = 0
            receipt['peak_tree_rss_bytes'] = max(rss, receipt['peak_tree_rss_bytes'])
            remaining = end - time.monotonic()
            if rss >= receipt['rss_limit_bytes']:
                reason = 'memory_limit'
            if remaining <= 0 or reason:
                reason = reason or 'deadline_or_seconds_limit'
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                break
            if remaining <= 60 and not graceful and (out / 'worker-state.json').exists():
                # Installed callbacks stop after a batch, then validate/save. Hard bound wins.
                os.kill(process.pid, signal.SIGUSR1)
                graceful = True
            time.sleep(min(1, max(0.01, remaining)))
    state_path = out / 'worker-state.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    receipt.update(worker=state, returncode=process.returncode, stop_reason=reason,
                   graceful_stop_requested=graceful, finished=dt.datetime.now(dt.timezone.utc).isoformat())
    complete = process.returncode == 0 and state.get('completed_epochs') == config['epochs'] and not state.get('partial_epoch')
    receipt['status'] = 'complete' if complete else 'incomplete' if reason or graceful else 'failed'
    receipt['checkpoints'] = {}
    for name in ('best.pt', 'last.pt'):
        path = out / 'train/weights' / name
        if path.exists():
            receipt['checkpoints'][name] = {'path': str(path), 'sha256': digest(path)}
    write(out / 'receipt.json', receipt)
    print(json.dumps(receipt, indent=2))
    if receipt['status'] == 'failed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
