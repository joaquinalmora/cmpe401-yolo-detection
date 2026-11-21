# GPU retraining on Kaggle — protocol (frozen November 21, 2026, before training)

## Question

How much validation accuracy does a larger model with a GPU-scale training budget add over the course baseline, and what does it cost on the Apple Neural Engine? The course baseline is YOLO11n, 20 epochs on a laptop CPU at batch 2: 0.14850 validation mAP50–95 ([baseline report](../reports/baseline-640-2026-10-15.md)).

This is a development comparison on the VisDrone **validation** split. VisDrone test-dev is closed ([claim](../outputs/final-test-dev.claim)) and is neither downloaded nor scored. Earlier studies already used validation for analysis, so these numbers are validation evidence, not an independent held-out result.

## Candidate (fixed before training)

| Setting | Value | Why |
| --- | --- | --- |
| Model | YOLO11s, COCO-pretrained `yolo11s.pt` | Next size up; still small enough for the edge study |
| Epochs | 100 | Typical full schedule; the baseline's 20 CPU epochs had not converged |
| Image size | 640 | Matches the course candidate and the edge study |
| Batch | 16 | GPU-scale; the baseline's batch 2 was a CPU-memory limit |
| Optimizer and schedule | Ultralytics 8.4.163 defaults (`optimizer=auto`, `close_mosaic=10`, AMP) | No tuning on validation |
| Seed | 401, `deterministic=True` | Same seed as the baseline |
| Hardware | One Kaggle GPU, free tier | No paid compute |

Only one run is made. If the session ends early, the last saved checkpoint is reported as a partial run with its epoch count, and no second run is started without a new decision.

## Data

The notebook downloads the same Ultralytics mirror archives recorded in `data/VisDrone/provenance.json` (train and val only), checks their SHA-256, and converts them with this repository's `prepare_data.py`, embedded unchanged. Before training, the SHA-256 over each split's label files must equal the local conversion:

- train (6,471 files): `38a1facf559c573607c2225ee4a4ae49e15f36d238a43df9c9000703c28acfc6`
- val (548 files): `fffb5dcb42173bb5006a536a68c42bd0582e392ea5b03a590e71304ee0c7cd9d`

A mismatch stops the notebook before training.

## Evaluation

Both checkpoints are scored locally with one script and identical settings: Ultralytics 8.4.163, validation split, image size 640, batch 2, confidence 0.001, NMS IoU 0.7, max detections 902, CPU. These are the settings of the earlier resolution matrix, which reproduced the baseline's 0.14851.

- **Primary:** mAP50–95 of the final-epoch checkpoint (`last.pt`). It involves no selection on validation.
- **Secondary:** mAP50, per-class mAP50–95, and `best.pt`, which Ultralytics selects on validation fitness and is therefore optimistic.
- **Deployment:** the final-epoch checkpoint is exported to Core ML FP16 and timed with the existing edge benchmark, next to the baseline's 10.1 ms.

The report states the gain without attributing it to one factor, because model size, epochs, batch size and hardware all change at once. No significance claim is made from one seed.
