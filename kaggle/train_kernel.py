"""Kaggle GPU training for docs/gpu-retrain-20261121.md.

kaggle/build.py embeds prepare_data.py into a built copy; edit this template, not the copy.
--smoke trains one CPU epoch on already converted local data, for the process E2E.
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

PREPARE_SOURCE = None  # replaced by kaggle/build.py
PREPARE_SHA256 = None
WEIGHTS = None  # replaced by kaggle/build.py, e.g. 'yolo11s.pt'
IMGSZ = None
ULTRALYTICS = '8.4.163'
ARCHIVE_SHA256 = {
    'train': '86a77eba93137bfc16e4993860de9245b0675c0dba0d3ab98fb458699e256f84',
    'val': 'abeea063037e5d20398837deb11084e652402a34ddf4f207bdf541a6f2a35ef9',
}
LABEL_SHA256 = {
    'train': '38a1facf559c573607c2225ee4a4ae49e15f36d238a43df9c9000703c28acfc6',
    'val': 'fffb5dcb42173bb5006a536a68c42bd0582e392ea5b03a590e71304ee0c7cd9d',
}
PRETRAINED_SHA256 = {
    'yolo11s.pt': '85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5',
    'yolo11n.pt': '0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1',
    'yolov8s.pt': '1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a',
    'yolo26s.pt': '646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b',
}
# Kaggle ends sessions at 12 h and may discard outputs then; stop at an epoch boundary first.
BUDGET_SECONDS = 10.5 * 3600
NAMES = ['pedestrian', 'people', 'bicycle', 'car', 'van', 'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor']
CANDIDATE = dict(epochs=100, imgsz=IMGSZ, batch=16, seed=401, deterministic=True, workers=4, save_period=10)
SMOKE = dict(epochs=1, imgsz=320, batch=2, seed=401, deterministic=True, workers=0, device='cpu')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def label_digest(directory):
    files = sorted(Path(directory).glob('*.txt'), key=lambda p: p.name)
    return hashlib.sha256(''.join(f'{sha256(p)}  {p.name}\n' for p in files).encode()).hexdigest(), len(files)


def prepare(work):
    if hashlib.sha256(PREPARE_SOURCE.encode()).hexdigest() != PREPARE_SHA256:
        raise SystemExit('Embedded prepare_data.py differs from its recorded hash')
    script = work / 'prepare_data.py'
    script.write_text(PREPARE_SOURCE)
    subprocess.run([sys.executable, '-B', str(script), '--splits', 'train', 'val'], check=True)
    root = work / 'data' / 'VisDrone'
    provenance = json.loads((root / 'provenance.json').read_text())
    for split, expected in ARCHIVE_SHA256.items():
        if provenance['splits'][split]['sha256'] != expected:
            raise SystemExit(f'{split} archive differs from the recorded mirror archive')
    return root, provenance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--work', type=Path, default=Path('/tmp/yolo'))
    parser.add_argument('--out', type=Path, default=Path('/kaggle/working'))
    parser.add_argument('--smoke', type=Path, help='converted local dataset root; trains one CPU epoch')
    parser.add_argument('--expect', nargs=2, metavar=('TRAIN', 'VAL'), help='label digests for --smoke')
    args = parser.parse_args()
    started = time.time()
    if args.smoke:
        root, provenance, expected, settings, weights = args.smoke.resolve(), None, dict(zip(['train', 'val'], args.expect)), SMOKE, 'yolo11n.pt'
    else:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', f'ultralytics=={ULTRALYTICS}'], check=True)
        args.work.mkdir(parents=True, exist_ok=True)
        root, provenance = prepare(args.work)
        expected, settings, weights = LABEL_SHA256, dict(CANDIDATE, device=0), WEIGHTS
    digests = {}
    for split in ('train', 'val'):
        digest, count = label_digest(root / 'labels' / split)
        if digest != expected[split]:
            raise SystemExit(f'{split} labels differ from the local conversion; training not started')
        digests[split] = dict(sha256=digest, files=count)

    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.utils.downloads import attempt_download_asset
    if ultralytics.__version__ != ULTRALYTICS:
        raise SystemExit(f'Ultralytics {ultralytics.__version__} installed; protocol requires {ULTRALYTICS}')
    weights = attempt_download_asset(weights)
    if sha256(weights) != PRETRAINED_SHA256[Path(weights).name]:
        raise SystemExit(f'{weights} differs from the pinned pretrained checkpoint')
    args.out.mkdir(parents=True, exist_ok=True)
    data = args.out / 'data.yaml'
    data.write_text(f'path: {root}\ntrain: images/train\nval: images/val\nnames:\n'
                    + ''.join(f'  {i}: {n}\n' for i, n in enumerate(NAMES)))
    model = YOLO(weights)
    guard = dict(stopped_early=False)

    def optimizer(trainer):
        group = trainer.optimizer.param_groups[0]
        guard['optimizer'] = dict(name=type(trainer.optimizer).__name__, lr=group['lr'], momentum=group.get('momentum'))

    def budget(trainer):
        elapsed = time.time() - started
        if elapsed + 1.5 * elapsed / (trainer.epoch + 1) > BUDGET_SECONDS and trainer.epoch + 1 < trainer.epochs:
            trainer.stop = guard['stopped_early'] = True

    model.add_callback('on_train_start', optimizer)
    model.add_callback('on_fit_epoch_end', budget)
    model.train(data=str(data), project=str(args.out / 'run'), name='train', exist_ok=False, **settings)
    run = args.out / 'run' / 'train'
    rows = (run / 'results.csv').read_text().strip().splitlines()[1:]
    receipt = dict(
        protocol='docs/gpu-retrain-20261121.md', smoke=bool(args.smoke), settings=settings,
        status='complete' if len(rows) == settings['epochs'] else 'partial', budget_seconds=BUDGET_SECONDS,
        optimizer=guard.get('optimizer'),
        pretrained=weights, pretrained_sha256=sha256(weights), labels=digests,
        archives=provenance and {s: provenance['splits'][s] for s in ('train', 'val')},
        completed_epochs=len(rows), wall_seconds=round(time.time() - started, 1),
        checkpoints={p.name: sha256(p) for p in sorted((run / 'weights').glob('*.pt'))},
        device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        versions=dict(python=platform.python_version(), torch=torch.__version__, ultralytics=ultralytics.__version__),
        test_dev_downloaded=False,
    )
    (args.out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
