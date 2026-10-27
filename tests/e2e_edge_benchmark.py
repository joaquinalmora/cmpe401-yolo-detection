"""Process E2E for the edge-deployment benchmark runner, written before the runner.

Uses the public pretrained yolo11n.pt and generated images only; never the course
candidate, VisDrone or test-dev. Ways the runner could fail:
- export writes artifacts beside, or modifies, the frozen checkpoint;
- a backend silently falls back (ONNX not used, Core ML compute unit ignored);
- validation reaches a test split, or settings drift between configurations;
- latency counts the wrong number of timings or omits warmup;
- a configuration over its time or memory cap is not stopped and recorded,
  the gross cap does not leave later configurations unattempted, or a failure
  aborts the remaining configurations;
- the activation can be reused, a changed checkpoint/data file is accepted,
  an expired deadline is accepted, or outputs are overwritten.
"""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / 'edge_benchmark.py'
PRETRAINED = ROOT / 'yolo11n.pt'
CONFIGS = ['T32', 'T32-mt', 'O32', 'C16-cpu', 'C16-ne', 'C8-ne']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(output):
    assert output.is_relative_to(ROOT / 'outputs'), 'runner writes only under outputs/'
    output.mkdir(parents=True, exist_ok=False)
    checks = []

    def invoke(name, *args, success=True, timeout=1800):
        proc = subprocess.run([sys.executable, '-B', str(RUNNER), *map(str, args)], capture_output=True, text=True,
                              timeout=timeout, env=os.environ | {'PYTHONDONTWRITEBYTECODE': '1'})
        (output / (name + '.log')).write_text(proc.stdout + proc.stderr)
        assert (proc.returncode == 0) == success, name + '\n' + proc.stdout[-3000:] + proc.stderr[-3000:]
        return proc

    def load(path):
        return json.loads(Path(path).read_text())

    from PIL import Image, ImageDraw
    import random
    rng = random.Random(401)
    data = output / 'data'
    for split in ['train', 'val']:
        (data / 'images' / split).mkdir(parents=True)
        (data / 'labels' / split).mkdir(parents=True)
        for i in range(6):
            image = Image.new('RGB', (96, 96), tuple(rng.randrange(256) for _ in range(3)))
            x, y = rng.randrange(10, 50), rng.randrange(10, 50)
            ImageDraw.Draw(image).rectangle([x, y, x + 30, y + 30], fill=(250, 250, 250))
            image.save(data / 'images' / split / ('%02d.png' % i))
            (data / 'labels' / split / ('%02d.txt' % i)).write_text('0 %.4f %.4f %.4f %.4f\n' % ((x + 15) / 96, (y + 15) / 96, 30 / 96, 30 / 96))
    (data / 'images' / 'test').mkdir()
    (data / 'images' / 'test' / 'sentinel.png').write_bytes(b'not an image: the runner must never read test')
    from ultralytics import YOLO
    names = YOLO(str(PRETRAINED)).names
    checkpoint = output / 'frozen' / 'yolo11n.pt'
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(PRETRAINED.read_bytes())
    os.chmod(checkpoint, 0o444)
    frozen_listing = sorted(p.name for p in checkpoint.parent.iterdir())

    def config(name, limits=None, checkpoint_path=checkpoint, gate=None):
        value = dict(study='edge-deployment-v1',
                     checkpoints={'64': dict(path=str(checkpoint_path), sha256=digest(checkpoint_path))},
                     data=dict(path=str(data), train='images/train', val='images/val', names=names),
                     schedule=[dict(resolution='64', configuration=c, mode='full') for c in CONFIGS],
                     gate=gate, cooldown_seconds=0, raw_images=3,
                     validation=dict(batch=1, rect=False, conf=0.001, iou=0.7, max_det=902),
                     latency=dict(images=4, warmups=3, passes=2, conf=0.25, iou=0.7, max_det=300),
                     limits=dict(gross_seconds=1500, configuration_seconds=600, rss_bytes=3_000_000_000,
                                 sample_seconds=0.2) | (limits or {}))
        path = output / (name + '.json')
        path.write_text(json.dumps(value, indent=1))
        return path

    deadline = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    out = lambda name: output / name
    invoke('plan', 'plan', '--config', config('main'), '--output', out('plan'))
    plan = load(out('plan') / 'plan.json')
    assert plan['checkpoints']['64']['sha256'] == digest(checkpoint) and len(plan['data']['val_images']) == 6
    assert 'test' not in json.dumps(plan['data']['yaml'])
    invoke('run', 'run', '--plan', out('plan'), '--output', out('run'), '--deadline', deadline)
    result = load(out('run') / 'results.json')
    rows = {r['configuration']: r for r in result['rows']}
    assert list(rows) == CONFIGS and all(r['status'] == 'complete' for r in rows.values()), rows
    for row in rows.values():
        assert len(row['latency']['timings_ms']) == 8 and row['latency']['median_ms'] > 0
        assert row['peak_rss_bytes'] > 0 and row['validation']['images'] == 6
        assert row['validation']['settings'] == dict(batch=1, rect=False, conf=0.001, iou=0.7, max_det=902)
        assert row['backend']['format'] == {'T32': 'pytorch', 'T32-mt': 'pytorch', 'O32': 'onnx'}.get(row['configuration'], 'coreml')
    assert rows['O32']['backend']['onnxruntime_threads'] == 2 and rows['O32']['backend']['session_providers'] == ['CPUExecutionProvider']
    assert rows['C16-cpu']['backend']['compute_units'] == 'CPU_ONLY' and rows['C16-ne']['backend']['compute_units'] == 'CPU_AND_NE'
    assert all(rows[c]['artifact']['sha256'] and rows[c]['artifact']['bytes'] > 0 for c in CONFIGS[2:])
    assert rows['C8-ne']['artifact']['sha256'] != rows['C16-ne']['artifact']['sha256']
    assert abs(rows['O32']['validation']['map50_95'] - rows['T32']['validation']['map50_95']) <= 0.002
    agreement = rows['O32']['raw_agreement']
    assert agreement['images'] == 3 and agreement['max_box_abs_px'] <= 0.05 and agreement['max_score_abs'] <= 1e-4, agreement
    assert rows['O32']['faithful'] is True
    assert rows['T32']['latency']['torch_threads'] == 2 and rows['T32']['latency']['load_seconds'] > 0
    assert rows['T32-mt']['latency']['torch_threads'] > 2
    assert all(rows[c]['backend']['compute_plan']['available'] for c in ['C16-cpu', 'C16-ne', 'C8-ne']), \
        [rows[c]['backend']['compute_plan'] for c in ['C16-cpu', 'C16-ne', 'C8-ne']]
    assert all('raw_agreement' in rows[c] for c in CONFIGS[2:])
    assert digest(checkpoint) == plan['checkpoints']['64']['sha256'] and sorted(p.name for p in checkpoint.parent.iterdir()) == frozen_listing
    assert result['checkpoints_unchanged'] is True and result['status'] == 'complete'
    checks.append('all six configurations export from a copy, validate with identical settings, time 4x2 images and record backend evidence')

    proc = invoke('deny-reuse', 'run', '--plan', out('plan'), '--output', out('run-again'), '--deadline', deadline, success=False)
    assert 'already consumed' in proc.stderr
    invoke('deny-overwrite', 'plan', '--config', output / 'main.json', '--output', out('plan'), success=False)
    past = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
    invoke('plan-late', 'plan', '--config', config('late'), '--output', out('plan-late'))
    invoke('deny-expired', 'run', '--plan', out('plan-late'), '--output', out('run-late'), '--deadline', past, success=False)
    changed = output / 'changed.pt'
    changed.write_bytes(PRETRAINED.read_bytes())
    invoke('plan-changed', 'plan', '--config', config('changed', checkpoint_path=changed), '--output', out('plan-changed'))
    changed.write_bytes(PRETRAINED.read_bytes() + b'\0')
    invoke('deny-changed', 'run', '--plan', out('plan-changed'), '--output', out('run-changed'), '--deadline', deadline, success=False)
    checks.append('activation is single-use; expired deadlines, changed checkpoints and overwrites are refused')

    invoke('plan-memory', 'plan', '--config', config('memory', dict(rss_bytes=60_000_000)), '--output', out('plan-memory'))
    invoke('run-memory', 'run', '--plan', out('plan-memory'), '--output', out('run-memory'), '--deadline', deadline)
    memory = load(out('run-memory') / 'results.json')
    assert all(r['status'] == 'memory_cap' for r in memory['rows']), memory['rows']
    invoke('plan-time', 'plan', '--config', config('time', dict(configuration_seconds=1, gross_seconds=2.5)), '--output', out('plan-time'))
    invoke('run-time', 'run', '--plan', out('plan-time'), '--output', out('run-time'), '--deadline', deadline)
    timed = load(out('run-time') / 'results.json')
    statuses = [r['status'] for r in timed['rows']]
    assert statuses[0] == 'timeout' and statuses[-1] == 'unattempted' and timed['status'] == 'gross_cap', statuses
    import psutil
    for record in memory['processes'] + timed['processes']:
        assert not psutil.pid_exists(record['pid']) or psutil.Process(record['pid']).create_time() != record['create_time']
    checks.append('per-configuration memory/time caps stop and record; the gross cap leaves the rest unattempted; no children survive')

    gate = dict(resolution='64', expected=-1.0, tolerance=1e-6)
    invoke('plan-gate', 'plan', '--config', config('gate', gate=gate), '--output', out('plan-gate'))
    invoke('run-gate', 'run', '--plan', out('plan-gate'), '--output', out('run-gate'), '--deadline', deadline)
    gated = load(out('run-gate') / 'results.json')
    assert gated['status'] == 'gate_failed' and gated['gate']['passed'] is False
    assert gated['gate']['settings']['rect'] is True and gated['gate']['settings']['batch'] == 2
    assert all(r['status'] == 'unattempted' for r in gated['rows']), gated['rows']
    checks.append('a failed historical-settings setup gate stops before the matrix')

    receipt = dict(status='passed', checks=checks, pretrained_public_weights=True, course_candidate_used=False,
                   visdrone_used=False, test_dev_used=False,
                   command=[sys.executable, '-B', str(Path(__file__).resolve()), '--output', str(output)])
    (output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    print(json.dumps(run(parser.parse_args().output.resolve()), indent=2))
