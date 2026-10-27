# Training versus inference resolution — October 15, 2026

All four validation cells completed using existing last-epoch 20 checkpoints, with no training or final test-dev access. The full-precision prediction/ground-truth caches retain all 548 validation images and 38,759 GT per cell; saved matching statistics reproduce AP within 1e-12.

![Resolution matrix](figures/resolution-matrix-20261015.png)

| Training resolution | Inference resolution | mAP50 | mAP50–95 |
| --- | --- | ---: | ---: |
| 320 | 320 | 0.11267 | 0.05590 |
| 320 | 640 | 0.17397 | 0.08982 |
| 640 | 320 | 0.12493 | 0.06393 |
| 640 | 640 | 0.26811 | 0.14851 |

Increasing inference resolution helps both fixed checkpoints: +3.392 percentage points for the 320-trained model and +8.457 points for the 640-trained model. Training at 640 retains an advantage at either inference size: +0.803 points at 320 and +5.869 points at 640. Thus merely enlarging inference input does not reproduce the 640-trained checkpoint’s result. These are descriptive contrasts for two single-seed training trajectories, not seed-independent causal estimates.

Both checkpoints are last epoch 20, avoiding the earlier best-epoch 16 versus 20 difference. The existing best-selected deployment comparison remains valid and separately labelled. Standalone reloaded-checkpoint validation can differ slightly from the original training-time CSV; the largest diagonal difference here is about 0.000074 mAP. No metric-driven retuning or repeated final scoring followed this study.

All cells use confidence 0.001, NMS IoU 0.7, batch 2, effective max_det 902, CPU and two threads. Geometry is cached unrounded in float32; scalar and cap boundaries passed the tiny four-cell E2E before this full run. Converted labels omit ignored regions/others, so these are Ultralytics validation metrics rather than official VisDrone challenge AP. The already-used final test-dev remains attached to its original candidate.

The full study took **63.1seconds**, with **0.689GB** peak sampled process-tree RSS, below its 600s / 3 GB limits.

[Independent verification](resolution-matrix-20261015-verification.json) · [original study receipt](../outputs/resolution-matrix-full-20261015/receipt.json) · [method and reproduction](../docs/resolution-matrix.md). Future size/class/localization analysis can reuse detections.npz without another model pass.
