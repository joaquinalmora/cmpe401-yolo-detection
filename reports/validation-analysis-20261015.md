# Validation resolution error analysis — 2026-10-15

640 pixels improves recall, especially for small objects; 320 pixels is faster. Both checkpoints were selected on validation mAP50-95 from the same 20-epoch budgets (640 selected epoch 20; 320 selected epoch 16).

All 548 validation images and 38,759 GT boxes were analyzed at confidence 0.25, matching IoU >=0.5, NMS IoU 0.7 and max_det 300. These fixed-threshold diagnostics differ from standard validation metrics at confidence 0.001.

| Diagnostic | 640 pixels | 320 pixels |
|---|---:|---:|
| Overall recall | 36.43% | 19.37% |
| Small recall | 23.26% | 6.91% |
| Medium recall | 63.45% | 43.96% |
| Large recall | 83.24% | 73.69% |
| Matched GT | 14,120 | 7,507 |
| Missed GT | 24,639 | 31,252 |
| Unmatched predictions | 7,593 | 4,846 |
| Median latency (ms) | 22.33 | 8.12 |
| Mean latency (ms) | 22.60 | 8.66 |

The 640 checkpoint recovers 6,185 of 26,586 small GT boxes versus 1,838 at 320. Bicycle recall is almost absent at either resolution (1 of 1,287 at 640; 0 at 320). Pedestrian misses also remain substantial: 6,597 of 8,844 at 640, compared with 8,326 at 320. This supports retaining 640 for accuracy while reporting its latency cost. These single-seed results do not establish uncertainty bounds.

## Per-class errors

| Class | GT | 640 matched / missed / FP | 320 matched / missed / FP |
|---|---:|---:|---:|
| pedestrian | 8,844 | 2247 / 6597 / 1903 | 518 / 8326 / 710 |
| people | 5,125 | 525 / 4600 / 258 | 0 / 5125 / 1 |
| bicycle | 1,287 | 1 / 1286 / 1 | 0 / 1287 / 0 |
| car | 14,064 | 9653 / 4411 / 4314 | 6740 / 7324 / 3928 |
| van | 1,975 | 459 / 1516 / 302 | 102 / 1873 / 84 |
| truck | 750 | 146 / 604 / 120 | 36 / 714 / 39 |
| tricycle | 1,045 | 87 / 958 / 68 | 3 / 1042 / 8 |
| awning-tricycle | 532 | 13 / 519 / 41 | 0 / 532 / 2 |
| bus | 251 | 76 / 175 / 38 | 23 / 228 / 15 |
| motor | 4,886 | 913 / 3973 / 548 | 85 / 4801 / 59 |

## Representative difficult cases

Source images are from the prepared VisDrone2019-DET validation split. These shareable copies are byte-identical to the generated overlays; [copy manifest](shareable-figure-copies-20261015.json).

Red boxes mark missed GT; orange boxes mark unmatched predictions. To keep images readable, each overlay displays at most the first 60 boxes of each error type; complete coordinates are in cached analysis JSON. Examples are the three images with the largest total error counts for each checkpoint, not a random sample.

640 pixels — 0000295_02400_d_0000033.jpg: 229 misses, 54 unmatched predictions.
![Error overlay](figures/validation-errors-640-1-20261015.jpg)

640 pixels — 0000295_01800_d_0000030.jpg: 223 misses, 45 unmatched predictions.
![Error overlay](figures/validation-errors-640-2-20261015.jpg)

640 pixels — 0000295_02000_d_0000031.jpg: 220 misses, 31 unmatched predictions.
![Error overlay](figures/validation-errors-640-3-20261015.jpg)

320 pixels — 0000295_02400_d_0000033.jpg: 288 misses, 11 unmatched predictions.
![Error overlay](figures/validation-errors-320-1-20261015.jpg)

320 pixels — 0000295_02000_d_0000031.jpg: 276 misses, 14 unmatched predictions.
![Error overlay](figures/validation-errors-320-2-20261015.jpg)

320 pixels — 0000295_01800_d_0000030.jpg: 269 misses, 18 unmatched predictions.
![Error overlay](figures/validation-errors-320-3-20261015.jpg)

## Limits and evidence

Converted GT omits ignored regions and others. Unmatched predictions may include ignored-region detections. These are validation diagnostics, not official VisDrone challenge AP. Original-pixel areas are reconstructed from prepared normalized labels. Confidence-ordered greedy class matching can differ from maximum-cardinality assignment.

Latency measures the same frozen 32 sorted images, one-image filepath decoding/preprocessing/inference/NMS, two CPU threads, one setup call and three warmup calls. Median is 22.33 ms at 640 versus 8.12 ms at 320 (about 2.75 times faster at 320). This small fixed subset and sequential order limit generalization.

Prediction caches retain checkpoint/receipt/source/image/label hashes. `analyze_detection.py analyze` reproduces matching without model imports. Synthetic public CLI E2E covers duplicate/class/threshold/boundary/empty cases. The external supervisor completed both passes in 28.60 seconds, peak sampled tree RSS 513 MB / 510 MB, within 600 seconds and 3 GB. Test-dev was not scored.

- [640 cache](../outputs/validation-analysis-640-20261015/predictions.json)
- [320 cache](../outputs/validation-analysis-320-20261015/predictions.json)
- [Supervisor receipt](../outputs/validation-analysis-supervisor-20261015.json)
- [Method and rerun commands](../docs/validation-analysis.md)
