# GPU retraining on Kaggle — protocol (frozen November 21, 2026, before training)

Independent review: approved with changes, all applied below.

## Question

How much validation accuracy does a larger model with a GPU-scale training budget add over the course baseline, and what does it cost on the Apple Neural Engine? The course baseline is YOLO11n, 20 epochs on a laptop CPU at batch 2: 0.14850 validation mAP50–95 ([baseline report](../reports/baseline-640-2026-10-15.md)).

This is a development comparison on the VisDrone **validation** split. VisDrone test-dev is closed ([claim](../outputs/final-test-dev.claim)) and is neither downloaded nor scored. Earlier studies already used validation for analysis, so these numbers are validation evidence, not an independent held-out result.

## Candidate (fixed before training)

| Setting | Value | Why |
| --- | --- | --- |
| Model | YOLO11s, COCO-pretrained `yolo11s.pt` | Next size up; still small enough for the edge study |
| Epochs | 100 | Typical full schedule; the baseline's best score came at its final epoch, so convergence was not established |
| Image size | 640 | Matches the course candidate and the edge study |
| Batch | 16 | GPU-scale; the baseline's batch 2 was a CPU-memory limit |
| Optimizer and schedule | Ultralytics 8.4.163 defaults (`optimizer=auto`, `close_mosaic=10`, AMP) | No tuning on validation |
| Seed | 401, `deterministic=True` | Same seed as the baseline |
| Hardware | One Kaggle T4 (`--accelerator NvidiaTeslaT4`), free tier | No paid compute. Expected 3–6 h |
| Pretrained weights | SHA-256 `85a76fe8…502d5`, checked before training | |

Only one run is made. Kaggle ends sessions at 12 hours and may discard outputs then, so the kernel stops at an epoch boundary when the next epoch is projected to pass 10.5 hours. That run is reported as partial with its epoch count, and no second run is started without a new decision.

## Data

The notebook downloads the same Ultralytics mirror archives recorded in `data/VisDrone/provenance.json` (train and val only), checks their SHA-256, and converts them with this repository's `prepare_data.py`, embedded unchanged. Before training, the SHA-256 over each split's label files must equal the local conversion:

- train (6,471 files): `38a1facf559c573607c2225ee4a4ae49e15f36d238a43df9c9000703c28acfc6`
- val (548 files): `fffb5dcb42173bb5006a536a68c42bd0582e392ea5b03a590e71304ee0c7cd9d`

A mismatch stops the notebook before training.

## Evaluation

All checkpoints are scored locally with [`score_gpu_candidate.py`](../score_gpu_candidate.py), frozen before training, with identical settings: Ultralytics 8.4.163, validation split, image size 640, batch 2, confidence 0.001, NMS IoU 0.7 and max detections fixed at 902 on every batch (the earlier resolution matrix's cap; the official VisDrone limit is 500). Re-scoring the baseline's final checkpoint with this script gave **0.14851**, matching the resolution matrix; the comparison uses that number.

- **Primary:** mAP50–95 of the final-epoch checkpoint (`last.pt`). It involves no selection on validation.
- **Secondary:** mAP50, per-class mAP50–95, and `best.pt`, which Ultralytics selects on validation fitness and is therefore optimistic.
- **Deployment:** the final-epoch checkpoint is exported to Core ML FP16 and timed with the existing edge benchmark, next to the baseline's 10.1 ms.

The report states the gain without attributing it to one factor. Relative to the baseline, all of these change at once: model size (n→s), epochs (20→100), batch (2→16), nominal batch for gradient accumulation (`nbs` 2→64), optimizer and learning rate (AdamW at 0.000714 → `auto`, which picks MuSGD at 0.01 for this many iterations), mosaic closing for the last 10 epochs (`close_mosaic` 0→10) and mixed precision on a GPU. No significance claim is made from one seed.

Verification limit: the process E2E builds the kernel and trains one CPU epoch on local smoke data. It does not exercise the pip install, archive download and conversion, the GPU path or YOLO11s; the kernel's own checks cover those on Kaggle before training.
