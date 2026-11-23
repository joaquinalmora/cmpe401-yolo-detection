"""Process E2E for the Kaggle training kernel. Failures to catch: the embedded prepare_data.py drifts
from the repository copy, the kernel is public or lacks GPU/internet, a label mismatch still starts
training, a smoke epoch leaves no checkpoint or receipt, and an edited embedded converter is accepted."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / 'data' / 'smoke'


def digest(directory):
    files = sorted(Path(directory).glob('*.txt'), key=lambda p: p.name)
    text = ''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in files)
    return hashlib.sha256(text.encode()).hexdigest()


def kernel(built, out, *expect):
    return subprocess.run([sys.executable, '-B', str(built / 'kernel.py'), '--smoke', str(SMOKE),
                           '--out', str(out), '--expect', *expect], cwd=ROOT, capture_output=True, text=True,
                          timeout=900)


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    built = output / 'build'
    subprocess.run([sys.executable, '-B', str(ROOT / 'kaggle/build.py'), '--username', 'e2e-user', '--out', str(built),
                    '--model', 'yolo26s.pt', '--imgsz', '960', '--slug', 'e2e-arm'], check=True, capture_output=True)
    meta = json.loads((built / 'kernel-metadata.json').read_text())
    assert meta['is_private'] and meta['enable_gpu'] and meta['enable_internet'] and meta['id'] == 'e2e-user/cmpe401-e2e-arm'

    spec = importlib.util.spec_from_file_location('built_kernel', built / 'kernel.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.PREPARE_SOURCE == (ROOT / 'prepare_data.py').read_text()
    assert module.CANDIDATE['imgsz'] == 960 and module.WEIGHTS == 'yolo26s.pt' and 'yolo26s.pt' in module.PRETRAINED_SHA256
    module.PREPARE_SOURCE += '\n# edited\n'
    try:
        module.prepare(output / 'tamper-work')
        raise AssertionError('edited embedded converter was accepted')
    except SystemExit as stop:
        assert 'differs' in str(stop)
    assert not (output / 'tamper-work').exists()

    train, val = digest(SMOKE / 'labels/train'), digest(SMOKE / 'labels/val')
    refused = kernel(built, output / 'mismatch', '0' * 64, val)
    assert refused.returncode != 0 and 'training not started' in refused.stderr, refused.stderr
    assert not (output / 'mismatch' / 'run').exists()

    done = kernel(built, output / 'smoke', train, val)
    assert done.returncode == 0, done.stderr[-3000:]
    receipt = json.loads((output / 'smoke' / 'receipt.json').read_text())
    weights = output / 'smoke' / 'run' / 'train' / 'weights'
    assert receipt['smoke'] and receipt['completed_epochs'] == 1 and not receipt['test_dev_downloaded']
    assert receipt['status'] == 'complete' and receipt['optimizer']['name'] in ('AdamW', 'MuSGD', 'SGD'), receipt['optimizer']
    assert receipt['checkpoints']['last.pt'] == hashlib.sha256((weights / 'last.pt').read_bytes()).hexdigest()
    assert receipt['labels']['val']['sha256'] == val and receipt['versions']['ultralytics'] == module.ULTRALYTICS
    result = dict(status='passed', checks=['embedded converter identical', 'private GPU kernel metadata',
                  'edited converter refused before writing', 'label mismatch refused before training',
                  'one smoke epoch with checkpoint and receipt', 'model and size set at build', 'optimizer and status recorded'], receipt=receipt)
    (output / 'e2e-receipt.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output.resolve())
