"""Bounded one-epoch YOLO11n CPU feasibility run on fixed VisDrone images."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'VisDrone'
OUT = ROOT / 'outputs' / 'smoke'


def sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main() -> None:
    os.environ['YOLO_CONFIG_DIR'] = str(ROOT / 'outputs' / 'config')
    os.environ['MPLCONFIGDIR'] = str(ROOT / 'outputs' / 'mplconfig')
    os.environ['OMP_NUM_THREADS'] = '2'
    os.environ['MKL_NUM_THREADS'] = '2'
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    import numpy as np
    import torch
    import ultralytics
    from ultralytics import YOLO
    from PIL import Image

    subset = ROOT / 'data' / 'smoke'
    selected = {}
    for split, count in [('train', 8), ('val', 4)]:
        names = sorted((DATA / 'images' / split).glob('*.jpg'))[:count]
        if len(names) != count:
            raise RuntimeError(f'{split}: need {count} source images')
        selected[split] = [image.name for image in names]
        for image in names:
            for kind, suffix in [('images', '.jpg'), ('labels', '.txt')]:
                source = DATA / kind / split / (image.stem + suffix)
                if not source.is_file():
                    raise RuntimeError(f'Missing source {source}')
                target = subset / kind / split / source.name
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    try:
                        os.link(source, target)
                    except PermissionError:
                        shutil.copy2(source, target)  # Read-only source mounted into writable scratch.
    config = subset / 'data.yaml'
    config.write_text(f'path: {subset}\ntrain: images/train\nval: images/val\nnames: {{0: pedestrian, 1: people, 2: bicycle, 3: car, 4: van, 5: truck, 6: tricycle, 7: awning-tricycle, 8: bus, 9: motor}}\n')
    torch.set_num_threads(2)
    started = time.perf_counter()
    model = YOLO('yolo11n.pt')
    source_checkpoint = Path('yolo11n.pt').resolve()
    training_observed = {'batches': 0, 'optimizer_steps': 0, 'optimizer_changed_weight': False}

    def on_train_start(trainer):
        torch.set_num_threads(2)  # select_device() resets CPU threads before this callback.
        training_observed['train_threads'] = torch.get_num_threads()
        training_observed['initial_parameters'] = {name: param.detach().cpu().clone() for name, param in trainer.model.named_parameters() if param.requires_grad}
        original_step = trainer.optimizer.step

        def counted_step(*args, **kwargs):
            result = original_step(*args, **kwargs)
            training_observed['optimizer_steps'] += 1
            return result

        trainer.optimizer.step = counted_step

    def on_train_batch_end(trainer):
        training_observed['batches'] += 1
        if any(not torch.equal(training_observed['initial_parameters'][name], param.detach().cpu()) for name, param in trainer.model.named_parameters() if name in training_observed['initial_parameters']):
            training_observed['optimizer_changed_weight'] = True

    model.add_callback('on_train_start', on_train_start)
    model.add_callback('on_train_batch_end', on_train_batch_end)
    loaded = time.perf_counter()
    model.train(data=str(config), epochs=1, imgsz=320, batch=2, nbs=2, device='cpu', workers=0, seed=401, project=str(ROOT / 'outputs'), name='smoke', exist_ok=False, plots=False, save=True, verbose=False)
    trained = time.perf_counter()
    checkpoint = OUT / 'weights' / 'best.pt'
    if not checkpoint.is_file():
        raise RuntimeError('Trained model checkpoint missing')
    restored = YOLO(str(checkpoint))
    if not training_observed['batches'] or not training_observed['optimizer_steps'] or not training_observed['optimizer_changed_weight']:
        raise RuntimeError(f'No optimizer-driven weight update observed: batches={training_observed["batches"]} steps={training_observed["optimizer_steps"]} changed={training_observed["optimizer_changed_weight"]}')
    with (OUT / 'results.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    loss_values = [float(value) for row in rows for key, value in row.items() if 'train/' in key and 'loss' in key and value]
    if not loss_values or not all(np.isfinite(value) for value in loss_values):
        raise RuntimeError('Missing or nonfinite training losses')
    image = subset / 'images' / 'val' / selected['val'][0]
    with Image.open(image) as im:
        pixels = np.asarray(im.convert('RGB').resize((320, 320)), dtype=np.float32).copy()
    tensor = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).div_(255)

    def first_tensor(result):
        if isinstance(result, torch.Tensor):
            return result
        if isinstance(result, (tuple, list)):
            for item in result:
                found = first_tensor(item)
                if found is not None:
                    return found
        return None

    model.model.eval()
    restored.model.eval()
    with torch.no_grad():
        raw_original = first_tensor(model.model(tensor))
        raw_restored = first_tensor(restored.model(tensor))
    if raw_original is None or raw_restored is None or not raw_original.numel() or not torch.isfinite(raw_original).all() or not torch.isfinite(raw_restored).all():
        raise RuntimeError('Raw model outputs missing, empty, or nonfinite')
    torch.testing.assert_close(raw_original, raw_restored, rtol=1e-3, atol=1e-4)
    torch.set_num_threads(2)
    original_prediction = model.predict(str(image), imgsz=320, device='cpu', verbose=False)[0].boxes.data.cpu().numpy()
    restored_prediction = restored.predict(str(image), imgsz=320, device='cpu', verbose=False)[0].boxes.data.cpu().numpy()
    np.testing.assert_allclose(original_prediction, restored_prediction, rtol=1e-5, atol=1e-5)
    predicted = time.perf_counter()
    record = {
        'purpose': 'pipeline feasibility only; one epoch, 8 training and 4 validation images',
        'versions': {'python': platform.python_version(), 'ultralytics': ultralytics.__version__, 'torch': str(torch.__version__)},
        'model': 'yolo11n.pt', 'device': 'cpu', 'imgsz': 320, 'batch': 2, 'nominal_batch_size': 2,
        'train_threads': training_observed['train_threads'], 'prediction_threads': torch.get_num_threads(),
        'selected_images': selected,
        'seconds': {'load': round(loaded-started, 2), 'train_including_validation': round(trained-loaded, 2), 'reload_and_predict': round(predicted-trained, 2)},
        'peak_process_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1024 if platform.system() != 'Darwin' else 1),
        'source_checkpoint': {'path': str(source_checkpoint), 'sha256': sha256(source_checkpoint)},
        'trained_checkpoint': {'path': str(checkpoint), 'sha256': sha256(checkpoint)},
        'finite_train_losses': loss_values, 'train_batches': training_observed['batches'],
        'optimizer_steps': training_observed['optimizer_steps'],
        'optimizer_changed_weight': training_observed['optimizer_changed_weight'],
        'raw_output_shape': list(raw_original.shape), 'raw_output_reload_matches': True,
        'prediction_boxes': len(restored_prediction), 'prediction_reload_matches': True,
    }
    (OUT / 'smoke-result.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    if len(sys.argv) == 2 and sys.argv[1] == '--worker':
        main()
    else:
        if OUT.exists():
            raise SystemExit(f'Refusing to overwrite existing smoke output: {OUT}')
        (ROOT / 'outputs').mkdir(exist_ok=True)
        log_path = ROOT / 'outputs' / 'smoke-run.log'
        if log_path.exists():
            raise SystemExit(f'Refusing to overwrite existing log: {log_path}')
        os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
        with log_path.open('w') as log:
            try:
                subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--worker'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900)
            except subprocess.TimeoutExpired as error:
                raise SystemExit(f'Smoke run exceeded 15 minutes; see {log_path}') from error
        print((OUT / 'smoke-result.json').read_text())
