"""Score checkpoints on VisDrone with the resolution matrix's settings (docs/gpu-retrain-20261121.md).

Every checkpoint gets the same call: CPU, 2 threads, batch 2, confidence 0.001, NMS IoU 0.7, and each declared
max-detections cap (default 902) forced on every batch, because Ultralytics otherwise adjusts max_det itself.
Image size and split are explicit; test scoring needs a claim file, created exclusively before inference.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
SETTINGS = dict(batch=2, conf=.001, iou=.7, device='cpu', workers=0, save_json=False, plots=False, verbose=False)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', nargs=2, action='append', metavar=('NAME', 'PATH'), required=True)
    parser.add_argument('--data', type=Path, default=ROOT / 'data' / 'VisDrone')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--max-det', type=int, nargs='+', default=[902], help='each cap is scored and reported')
    parser.add_argument('--claim', type=Path, help='required for test: created before scoring, refused if present')
    args = parser.parse_args()
    if args.split == 'test':
        if args.claim is None or len(args.checkpoint) != 1:
            parser.error('test scoring needs --claim and exactly one checkpoint')
        with open(args.claim, 'x') as claim:  # exclusive create: a second test pass is refused
            json.dump(dict(checkpoint=args.checkpoint[0], sha256=sha(args.checkpoint[0][1]), imgsz=args.imgsz,
                           max_det=args.max_det, created=time.time()), claim)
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
        for limit in args.max_det:
            seen = []

            def cap(validator, limit=limit):
                validator.args.max_det = limit
                seen.append(validator.args.max_det)

            model = YOLO(path)
            model.add_callback('on_val_batch_start', cap)
            started = time.perf_counter()
            label = name if len(args.max_det) == 1 else f'{name}-maxdet{limit}'
            metrics = model.val(data=str(data), project=str(out), name=label, exist_ok=False, split=args.split,
                                imgsz=args.imgsz, max_det=limit, **SETTINGS)
            results[label] = dict(checkpoint=str(Path(path).resolve()), sha256=sha(path), epoch=model.ckpt.get('epoch'),
                                  max_det=limit, metrics=metrics.results_dict, per_class=metrics.summary(),
                                  max_det_every_batch=set(seen) == {limit},
                                  wall_seconds=round(time.perf_counter() - started, 1))
            print(label, metrics.results_dict['metrics/mAP50-95(B)'], flush=True)
    receipt = dict(settings=dict(SETTINGS, split=args.split, imgsz=args.imgsz, max_det=args.max_det), versions=dict(python=sys.version.split()[0], torch=torch.__version__,
                   ultralytics=ultralytics.__version__), scorer_sha256=sha(__file__), results=results)
    (out / 'scores.json').write_text(json.dumps(receipt, indent=2, default=float) + '\n')


if __name__ == '__main__':
    main()
