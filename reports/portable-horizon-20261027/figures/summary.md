# Portable forty-epoch history reconstruction

Retained recorded histories — single-seed reused development; new 40-epoch schedules.

This is not a pure extra twenty-epoch effect: each new schedule differs from the historical twenty-epoch run from its start. Fixed endpoints only; no final candidate change or new test-dev access.

| Resolution | Epoch 20 mAP50–95 | Epoch 40 mAP50–95 | Change (percentage points) |
| --- | ---: | ---: | ---: |
| 640 | 0.14991399 | 0.16227061 | +1.2357 |
| 320 | 0.05961345 | 0.06625924 | +0.6646 |

![Retained histories and fixed endpoints](horizon-comparison.png)

![All train and validation loss components](loss-histories.png)

Loss aggregation/augmentation differ between training and validation; their absolute gap alone does not diagnose fitting. These curves establish neither complete convergence nor seed-robust superiority. Metrics are converted-label Ultralytics development measurements, not official VisDrone challenge scores.

The input retains eighty logged history rows and original result-file hashes. This regenerates figures and endpoint arithmetic, not predictions, AP matching, encoder tensors or historical resource verification. No data, labels, weights, models or ignored run files are opened. Unsigned hashes provide local integrity, not independent proof of provenance.
