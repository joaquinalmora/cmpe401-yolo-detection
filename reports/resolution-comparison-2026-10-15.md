# YOLO resolution comparison October 15 2026

Both full-data YOLO11n runs completed their fixed 20-epoch budgets. **640 pixels produced higher validation accuracy; 320 pixels reduced training time.** The queue finished normally at **5:50 a.m. October 15**, before the 8:45 a.m. cutoff. No run was partial or stopped by a resource limit.

## Matched results

The selected checkpoints maximize **Ultralytics validation mAP50–95** across each run's 20 epochs on the same 548 validation images. These are not official VisDrone challenge scores; test-dev remains unscored.

| Measure | 640 pixels | 320 pixels |
| --- | ---: | ---: |
| Epochs trained | 20 | 20 |
| Selected epoch | 20 | 16 |
| Validation precision | 0.38014 | 0.23031 |
| Validation recall | 0.29128 | 0.14734 |
| Validation mAP50 | 0.26804 | 0.11296 |
| Validation mAP50–95 | 0.14850 | 0.05669 |
| Full supervised wall time | 5 h 58 min 56 s | 1 h 48 min 4 s |
| Peak sampled worker-tree RSS | 1.192 GB | 0.790 GB |

640 pixels gained **9.181 percentage points** of validation mAP50–95 and 15.508 points of mAP50. Its full training wall time was **3.32 times** the 320-pixel run. This is a training-cost comparison; inference latency and object-size-specific recall still need measurement.

![Validation curves and total training time](../outputs/resolution-comparison-20261015/comparison.png)

## Controls and checkpoint verification

Both runs used the same pretrained YOLO11n hash, 6,471 training images, 548 validation images, seed 401, batch 2/nominal batch 2, AdamW settings, augmentations, 20 epochs, two numerical CPU threads and validation each epoch. The resolved configurations differ only in input resolution and the run-specific output/data-file paths; the dedicated data YAML contents are identical. Each run completed 64,720 batches. Fixed seeds do not guarantee identical augmentations or bit-identical numerical trajectories at different tensor sizes.

All CSV epoch values are finite. Both runs' best/last checkpoint hashes match their receipts. Static checkpoint metadata confirms epoch 20 for 640 best/last, epoch 16 for 320 best, and epoch 20 for 320 last. Embedded selected metrics/fitness agree with the CSV maxima. The 320 last-epoch mAP50–95 is 0.05583; the comparison correctly uses its validation-selected 0.05669 checkpoint.

[Comparison verification](resolution-comparison-20261015-verification.json) · [640 receipt](../outputs/overnight-640-20261014/receipt.json) · [320 receipt](../outputs/overnight-320-20261014/receipt.json) · [640 epoch metrics](../outputs/overnight-640-20261014/train/results.csv) · [320 epoch metrics](../outputs/overnight-320-20261014/train/results.csv).

## Interpretation and remaining work

The higher resolution is the stronger validation candidate in this single-seed comparison. It does not yet establish a measured small-object recall gain, statistical significance, or performance on test-dev. The 640 run achieved its highest score at its last epoch, so convergence is not established. The 320 run peaked at epoch 16 and ended slightly below that peak; this alone does not establish severe overfitting.

Complete validation error analysis, per-class and object-size diagnostics, matched inference latency, and a justified improvement cycle. Preserve both runs and any later neutral or negative result. Freeze final settings before test-dev scoring, retain the distinction from official VisDrone ignored-region/detection-limit rules, then finish reproduction, writing and the full submission check. The overnight queue is complete; the YOLO project is not submission-complete.

## Runtime metric-cap correction — October 15

This historical report predates discovery of a runtime validator adjustment. Both training-time validation runs actually used resolved max_det 902, despite requested 300. The later final test-dev pass resolved to 461; direct-predict diagnostics retained 300. See the [metric protocol erratum](metric-protocol-correction-2026-10-15.md). Original evidence/verification JSON remain intact; pending-work descriptions above are historical and superseded by [current results](results.md).
