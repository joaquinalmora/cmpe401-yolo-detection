"""Score checkpoints on VisDrone validation with the resolution matrix's settings (docs/gpu-retrain-20261121.md).

Every checkpoint gets the same call: CPU, 2 threads, image size 640, batch 2, confidence 0.001, NMS IoU 0.7
and max detections fixed at 902 per batch, because Ultralytics otherwise adjusts max_det itself.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
SETTINGS = dict(split='val', imgsz=640, batch=2, conf=.001, iou=.7, max_det=902, device='cpu', workers=0,
                save_json=False, plots=False, verbose=False)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', nargs=2, action='append', metavar=('NAME', 'PATH'), required=True)
    parser.add_argument('--data', type=Path, default=ROOT / 'data' / 'VisDrone')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.environ.update(CUDA_VISIBLE_DEVICES='-1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
                      YOLO_OFFLINE='true', YOLO_CONFIG_DIR=str(out / 'settings'), MPLCONFIGDIR=str(out / 'mplconfig'))
    import torch
    import ultralytics
    from ultralytics import YOLO
    torch.set_num_threads(2)
    data = out / 'data.yaml'
    data.write_text((ROOT / 'data' / 'visdrone.yaml').read_text().replace(
        next(l for l in (ROOT / 'data' / 'visdrone.yaml').read_text().splitlines() if l.startswith('path:')),
        f'path: {args.data.resolve()}'))
    results = {}
    for name, path in args.checkpoint:
        seen = []

        def cap(validator):
            validator.args.max_det = SETTINGS['max_det']
            seen.append(validator.args.max_det)

        model = YOLO(path)
        model.add_callback('on_val_batch_start', cap)
        started = time.perf_counter()
        metrics = model.val(data=str(data), project=str(out), name=name, exist_ok=False, **SETTINGS)
        results[name] = dict(checkpoint=str(Path(path).resolve()), sha256=sha(path), epoch=model.ckpt.get('epoch'),
                             metrics=metrics.results_dict, per_class=metrics.summary(),
                             max_det_every_batch=set(seen) == {SETTINGS['max_det']},
                             wall_seconds=round(time.perf_counter() - started, 1))
        print(name, metrics.results_dict['metrics/mAP50-95(B)'], flush=True)
    receipt = dict(settings=SETTINGS, versions=dict(python=sys.version.split()[0], torch=torch.__version__,
                   ultralytics=ultralytics.__version__), scorer_sha256=sha(__file__), results=results)
    (out / 'scores.json').write_text(json.dumps(receipt, indent=2, default=float) + '\n')


if __name__ == '__main__':
    main()
