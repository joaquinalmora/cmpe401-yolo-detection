"""Bounded CPU throughput pilot for YOLO11n on a fixed VisDrone train sample."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import resource
import shutil
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
SOURCE = Path(os.environ.get('CMPE401_YOLO_SOURCE_ROOT', ROOT)).resolve()
OUT = ROOT / 'outputs' / 'throughput-640'
TRAIN_COUNT = 128
VAL_COUNT = 16
SEED = 401
TRAIN_LIMIT_SECONDS = 180
WORKER_LIMIT_SECONDS = 240


def digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def copy_subset() -> tuple[Path, dict[str, list[str]]]:
    selected: dict[str, list[str]] = {}
    subset = ROOT / 'data' / 'throughput-640'
    for split, count in (('train', TRAIN_COUNT), ('val', VAL_COUNT)):
        pool = sorted((SOURCE / 'data' / 'VisDrone' / 'images' / split).glob('*.jpg'))
        expected = 6471 if split == 'train' else 548
        if len(pool) != expected:
            raise RuntimeError(f'{split}: expected {expected} source images, found {len(pool)}')
        rng = random.Random(SEED if split == 'train' else SEED + 1)
        names = sorted(image.name for image in rng.sample(pool, count))
        if len(set(names)) != count:
            raise RuntimeError(f'{split}: duplicate sampled image')
        selected[split] = names
        for name in names:
            stem = Path(name).stem
            for kind, filename in (('images', name), ('labels', stem + '.txt')):
                source = SOURCE / 'data' / 'VisDrone' / kind / split / filename
                target = subset / kind / split / filename
                if not source.is_file():
                    raise RuntimeError(f'Missing source: {source}')
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    shutil.copy2(source, target)
                elif digest(source) != digest(target):
                    raise RuntimeError(f'Existing subset differs from source: {target}')
    config = subset / 'data.yaml'
    config.write_text(
        f'path: {subset}\ntrain: images/train\nval: images/val\n'
        'names: {0: pedestrian, 1: people, 2: bicycle, 3: car, 4: van, 5: truck, 6: tricycle, 7: awning-tricycle, 8: bus, 9: motor}\n'
    )
    return config, selected


def summarize(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        'count': len(values),
        'mean_seconds': round(statistics.mean(values), 5),
        'median_seconds': round(statistics.median(values), 5),
        'p90_seconds': round(ordered[math.ceil(0.9 * len(ordered)) - 1], 5),
        'minimum_seconds': round(ordered[0], 5),
        'maximum_seconds': round(ordered[-1], 5),
    }


def worker() -> None:
    os.environ['YOLO_CONFIG_DIR'] = str(ROOT / 'outputs' / 'config')
    os.environ['MPLCONFIGDIR'] = str(ROOT / 'outputs' / 'mplconfig')
    os.environ['OMP_NUM_THREADS'] = '2'
    os.environ['MKL_NUM_THREADS'] = '2'
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    import numpy as np
    import torch
    import ultralytics
    from ultralytics import YOLO

    started = time.perf_counter()
    config, selected = copy_subset()
    copied = time.perf_counter()
    checkpoint = ROOT / 'yolo11n.pt'
    if not checkpoint.is_file():
        raise RuntimeError(f'Pretrained checkpoint missing: {checkpoint}; no download attempted')
    source_digest = digest(SOURCE / 'yolo11n.pt')
    if digest(checkpoint) != source_digest:
        raise RuntimeError('Scratch checkpoint differs from course project checkpoint')
    torch.set_num_threads(2)
    model = YOLO(str(checkpoint))
    loaded = time.perf_counter()
    observations: dict = {'batches': [], 'optimizer_steps': 0, 'changed_weight': False}

    def on_train_start(trainer):
        torch.set_num_threads(2)  # Ultralytics select_device resets CPU threads.
        observations['train_threads'] = torch.get_num_threads()
        observations['training_start'] = time.perf_counter()
        observations['initial_parameters'] = {
            name: param.detach().cpu().clone()
            for name, param in trainer.model.named_parameters() if param.requires_grad
        }
        original_step = trainer.optimizer.step

        def counted_step(*args, **kwargs):
            result = original_step(*args, **kwargs)
            observations['optimizer_steps'] += 1
            return result

        trainer.optimizer.step = counted_step

    def on_batch_start(trainer):
        observations['batch_start'] = time.perf_counter()

    def on_batch_end(trainer):
        now = time.perf_counter()
        observations['batches'].append(now - observations['batch_start'])
        observations['last_batch_end'] = now
        if now - observations['training_start'] >= TRAIN_LIMIT_SECONDS:
            trainer.stop = True
            observations['training_time_limit_hit'] = True

    def on_train_end(trainer):
        original = observations['initial_parameters']
        observations['changed_weight'] = any(
            not torch.equal(original[name], param.detach().cpu())
            for name, param in trainer.model.named_parameters() if name in original
        )
        del observations['initial_parameters']

    model.add_callback('on_train_start', on_train_start)
    model.add_callback('on_train_batch_start', on_batch_start)
    model.add_callback('on_train_batch_end', on_batch_end)
    model.add_callback('on_train_end', on_train_end)
    model.train(
        data=str(config), epochs=1, imgsz=640, batch=2, nbs=2, device='cpu', workers=0,
        seed=SEED, deterministic=True, project=str(ROOT / 'outputs'), name='throughput-640',
        exist_ok=False, plots=False, save=True, val=False, close_mosaic=0, verbose=False,
    )
    trained = time.perf_counter()
    durations = observations['batches']
    if observations.get('training_time_limit_hit'):
        raise RuntimeError(f'Training reached {TRAIN_LIMIT_SECONDS}s safety bound after {len(durations)} batches')
    if len(durations) != TRAIN_COUNT // 2 or observations['optimizer_steps'] < TRAIN_COUNT // 2 or not observations['changed_weight']:
        raise RuntimeError(f'Incomplete training or no weight update: batches={len(durations)} optimizer_steps={observations["optimizer_steps"]} changed={observations["changed_weight"]}')
    with (OUT / 'results.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    losses = [float(value) for row in rows for key, value in row.items() if 'train/' in key and 'loss' in key and value]
    if not losses or not all(np.isfinite(loss) for loss in losses):
        raise RuntimeError(f'Missing or nonfinite training loss: {losses}')
    best = OUT / 'weights' / 'best.pt'
    if not best.is_file():
        raise RuntimeError('Best checkpoint missing')
    warm = summarize(durations[:8])
    steady = summarize(durations[8:])
    full_steps = math.ceil(6471 / 2)
    receipt = {
        'purpose': 'CPU training throughput pilot only; not a baseline or accuracy result',
        'execution_root': str(ROOT), 'source_project': str(SOURCE),
        'versions': {'python': platform.python_version(), 'ultralytics': ultralytics.__version__, 'torch': str(torch.__version__)},
        'model': 'yolo11n.pt', 'checkpoint_source_sha256': source_digest,
        'settings': {'train_images': TRAIN_COUNT, 'validation_images': VAL_COUNT, 'epochs': 1, 'imgsz': 640, 'batch': 2, 'nbs': 2, 'device': 'cpu', 'workers': 0, 'train_threads': observations['train_threads'], 'seed': SEED, 'val_argument': False, 'close_mosaic': 0, 'training_limit_seconds': TRAIN_LIMIT_SECONDS, 'worker_timeout_seconds': WORKER_LIMIT_SECONDS},
        'selection': {'image_ids': selected, 'sha256': hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest()},
        'acceptance': {'batches': len(durations), 'optimizer_steps': observations['optimizer_steps'], 'changed_weight': observations['changed_weight'], 'finite_train_losses': losses},
        'seconds': {'copy_subset': round(copied-started, 3), 'load_model': round(loaded-copied, 3), 'training_batches_interval': round(observations['last_batch_end']-observations['training_start'], 3), 'model_train_call_total': round(trained-loaded, 3), 'worker_total': round(trained-started, 3)},
        'batch_timing': {'warm_first_8': warm, 'steady_remaining_56': steady, 'all_seconds': [round(v, 5) for v in durations]},
        'full_train_epoch_projection': {'steps': full_steps, 'batch_only_seconds_at_steady_median': round(full_steps*steady['median_seconds'], 1), 'batch_only_seconds_at_steady_p90': round(full_steps*steady['p90_seconds'], 1), 'note': 'Illustrative batch-only range from one 128-image 640px CPU sample; excludes full validation, checkpoint writing, data/cache differences, and epoch-to-epoch changes.'},
        'peak_process_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if platform.system() == 'Darwin' else 1024),
        'trained_checkpoint': {'path': str(best), 'sha256': digest(best)},
    }
    (OUT / 'throughput-result.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({key: receipt[key] for key in ('acceptance', 'seconds', 'batch_timing', 'full_train_epoch_projection', 'peak_process_rss_bytes') if key != 'batch_timing'} | {'batch_timing': {'warm_first_8': warm, 'steady_remaining_56': steady}}, indent=2))


if __name__ == '__main__':
    if len(sys.argv) == 2 and sys.argv[1] == '--worker':
        worker()
    else:
        if OUT.exists():
            raise SystemExit(f'Refusing to overwrite existing output: {OUT}')
        log = ROOT / 'outputs' / 'throughput-run.log'
        if log.exists():
            raise SystemExit(f'Refusing to overwrite existing log: {log}')
        log.parent.mkdir(exist_ok=True)
        os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
        with log.open('w') as stream:
            try:
                subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--worker'], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=WORKER_LIMIT_SECONDS, check=True)
            except subprocess.TimeoutExpired as error:
                raise SystemExit(f'Worker exceeded {WORKER_LIMIT_SECONDS}s; see {log}') from error
        print((OUT / 'throughput-result.json').read_text())
