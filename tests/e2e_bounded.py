"""Public CLI acceptance: safety rejection first; optional real tiny local train."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument('--train', action='store_true')
a = p.parse_args()
base = [sys.executable, '-B', str(ROOT / 'run_bounded.py')]
result = subprocess.run(base + ['--help'], capture_output=True, text=True)
assert result.returncode == 0, result.stderr
with tempfile.TemporaryDirectory(prefix='bounded-qa-') as tmp:
    out = Path(tmp) / 'expired'
    result = subprocess.run(base + ['--config', 'configs/baseline.yaml', '--output', str(out), '--deadline', '2020-01-01T00:00:00+00:00', '--seconds', '60'], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode != 0 and 'past' in result.stderr, result.stderr
    assert not out.exists()
if a.train:
    import yaml
    config = yaml.safe_load((ROOT / 'configs/resolution320.yaml').read_text())
    config.update(data=str(ROOT / 'data/smoke/data.yaml'), epochs=1, imgsz=320, workers=0)
    stamp = dt.datetime.now().strftime('%Y%m%d-%H%M%S')
    cfg = ROOT / 'outputs' / f'bounded-qa-{stamp}.yaml'
    cfg.write_text(yaml.safe_dump(config))
    out = ROOT / 'outputs' / f'bounded-qa-{stamp}'
    deadline = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=5)).isoformat()
    subprocess.run(base + ['--config', str(cfg), '--output', str(out), '--deadline', deadline, '--seconds', '240'], cwd=ROOT, check=True)
    receipt = json.loads((out / 'receipt.json').read_text())
    assert receipt['status'] == 'complete', receipt
    assert receipt['test_dev_scored'] is False
    os.environ['YOLO_CONFIG_DIR'] = str(out / 'settings')
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    import torch
    checkpoint = torch.load(out / 'train/weights/last.pt', map_location='cpu', weights_only=False)
    assert checkpoint['epoch'] == 0
    assert checkpoint['optimizer']['state'], 'optimizer state was stripped'
    assert receipt['worker']['batches'] == 4
    assert receipt['worker']['train_threads'] == 2
    assert receipt['worker']['completed_epochs'] == 1
    assert receipt['checkpoints']['last.pt']['sha256']
    assert receipt['checkpoints']['best.pt']['sha256']
    print(f'PASS real training receipt: {out / "receipt.json"}')
print('PASS CLI safety acceptance')
