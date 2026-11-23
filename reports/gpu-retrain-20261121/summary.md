# GPU retraining on Kaggle — result (November 23, 2026)

YOLO11s trained for 100 epochs on one free Kaggle T4, under the [reviewed protocol](../../docs/gpu-retrain-20261121.md). Every number below is on the VisDrone **validation** split. Test-dev stays closed and was not downloaded.

## Accuracy (frozen scorer, identical settings)

| Checkpoint | mAP50–95 | mAP50 |
| --- | --- | --- |
| Course baseline: YOLO11n, 20 CPU epochs | 0.1485 | 0.2681 |
| **YOLO11s, final epoch (`last.pt`, primary)** | **0.2208** | 0.3852 |
| YOLO11s, `best.pt` (selected on validation, optimistic) | 0.2316 | 0.4008 |

The primary result is **+0.072 mAP50–95, 49% relative**. Every class improved. The largest gains were bus (0.236 → 0.379), motor (0.107 → 0.199) and truck (0.139 → 0.223); bicycle rose from 0.012 to 0.057. During training, validation mAP50–95 peaked near epoch 60 (0.229) and finished at 0.220, so a shorter schedule would likely have done as well.

## Deployment cost on an Apple M4 (same session, back to back)

| Model | PyTorch FP32, 2 CPU threads (median) | Core ML FP16, Neural Engine (median) | Neural Engine mAP50–95 | Core ML package |
| --- | --- | --- | --- | --- |
| Baseline YOLO11n | 46.4 ms | 10.4 ms | 0.1469 | 5.1 MB |
| YOLO11s | 70.1 ms | **10.5 ms** | **0.2205** | 18 MB |

On the Neural Engine the larger model costs about 0.1 ms more per image (inference alone: 6.6 → 7.4 ms) and keeps 99.3% of its PyTorch accuracy. On the CPU it is 1.5× slower. Both runs passed their reproduction gate: each model's validation score in the benchmark matched the frozen scorer to within 1e-6. The PyTorch-only latency step measured 105 ms for YOLO11s against 49 ms for the baseline, an unexplained spread from the 70 ms full-mode median, so the CPU comparison is less stable than the Neural Engine one.

## What changed, all at once

Relative to the baseline, all of these change together: model size (n → s), epochs (20 → 100), batch size (2 → 16), nominal batch for gradient accumulation (2 → 64), optimizer and learning rate (AdamW at 0.000714 → MuSGD at 0.01 with momentum 0.9, chosen by `optimizer=auto` because the run exceeds 10,000 iterations; confirmed in the training log), mosaic closing for the last 10 epochs, and mixed precision on a GPU. The gain cannot be attributed to any one of them. This is one seed, and validation was also used in earlier analyses, so it is development evidence, not an independent held-out result.

## Run record

- 100 of 100 epochs completed in 2.9 hours on a Tesla T4 (Kaggle free tier, no paid compute). Status `complete`; the 10.5-hour guard did not trigger.
- The label check passed before training: the SHA-256 over 6,471 train and 548 val label files matched the local conversion. The pretrained `yolo11s.pt` matched its pinned hash.
- Both checkpoint hashes match between the Kaggle receipt and the downloaded files.
- Two earlier submissions failed before training because the account did not yet have GPU or internet access (phone verification). They used no GPU time and trained nothing.

[Kaggle receipt](kaggle-receipt.json) · [Training history](training-history.csv) · [Training arguments](training-args.yaml) · [Frozen-scorer results](candidate-scores.json) · [Baseline rescore](baseline-rescore.json) · Edge benchmark: [YOLO11s](edge-candidate.json), [baseline](edge-baseline.json) · Edge configurations: [YOLO11s](edge-gpu-retrain-candidate-20261123.json), [baseline](edge-gpu-retrain-baseline-20261123.json)
