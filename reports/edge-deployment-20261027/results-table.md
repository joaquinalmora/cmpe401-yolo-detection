# Edge deployment results

Run status: **complete**. Ultralytics validation metrics on converted labels; single run on one machine. Resource classes differ, so only 2-thread CPU rows are equal-resource comparisons.
Setup gate (historical settings, 640): passed, mAP50-95 0.1485071010 vs expected 0.1485071010368237 (tolerance 1e-06).

| Res | Config | Backend | Resource class | Status | mAP50-95 | Δ vs T32 | Median ms | p90 ms | Inference ms | Construct s | First predict s | Peak RSS MB | Artifact MB | Raw box p99 px (all anchors) | Raw box max px (kept anchors) | Raw score max | Faithful |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 640 | T32 | PyTorch FP32 (2 thr) | 2-thread CPU | complete | 0.14825 | 0.00000 | 44.11 | 47.99 | 40.00 | 0.04 | 0.17 | 499 | — | — | — | — | — |
| 640 | T32-mt | PyTorch FP32 (default thr) | unrestricted CPU | complete | 0.14826 | 0.00000 | 38.79 | 42.12 | 34.89 | 0.04 | 0.07 | 496 | — | — | — | — | — |
| 640 | O32 | ONNX Runtime FP32 (2 thr) | 2-thread CPU | complete | 0.14825 | -0.00000 | 35.59 | 38.33 | 29.97 | 0.01 | 0.08 | 596 | 10.6 | 0.0009 | 0.0001 | 0.000006 | faithful |
| 640 | C16-cpu | Core ML FP16, CPU only | Core ML-managed CPU | complete | 0.14779 | -0.00047 | 19.73 | 23.10 | 16.09 | 0.01 | 0.16 | 657 | 5.4 | 7.1498 | 0.7305 | 0.046862 | — |
| 640 | C16-ne | Core ML FP16, CPU+NE | accelerator-assisted | complete | 0.14694 | -0.00131 | 10.08 | 13.09 | 6.50 | 0.01 | 0.77 | 611 | 5.4 | 12.2531 | 0.6510 | 0.042266 | — |
| 640 | C8-ne | Core ML 8-bit palettized, CPU+NE | accelerator-assisted | complete | 0.14678 | -0.00147 | 9.61 | 12.81 | 6.23 | 0.01 | 0.82 | 664 | 2.9 | 31.3762 | 1.0533 | 0.139661 | — |
| 320 | C8-ne | Core ML 8-bit palettized, CPU+NE | accelerator-assisted | complete | 0.05590 | -0.00061 | 5.19 | 7.84 | 2.29 | 0.01 | 0.72 | 656 | 2.8 | 16.1292 | 0.6473 | 0.062675 | — |
| 320 | C16-ne | Core ML FP16, CPU+NE | accelerator-assisted | complete | 0.05641 | -0.00009 | 5.52 | 8.33 | 2.43 | 0.01 | 0.67 | 611 | 5.4 | 2.8054 | 0.2900 | 0.020667 | — |
| 320 | C16-cpu | Core ML FP16, CPU only | Core ML-managed CPU | complete | 0.05630 | -0.00020 | 8.27 | 10.93 | 5.29 | 0.01 | 0.16 | 635 | 5.4 | 4.4803 | 0.5568 | 0.023620 | — |
| 320 | O32 | ONNX Runtime FP32 (2 thr) | 2-thread CPU | complete | 0.05650 | -0.00000 | 8.75 | 11.71 | 5.59 | 0.01 | 0.04 | 587 | 10.5 | 0.0007 | 0.0000 | 0.000003 | faithful |
| 320 | T32-mt | PyTorch FP32 (default thr) | unrestricted CPU | complete | 0.05650 | -0.00000 | 14.07 | 17.23 | 11.12 | 0.04 | 0.16 | 514 | — | — | — | — | — |
| 320 | T32 | PyTorch FP32 (2 thr) | 2-thread CPU | complete | 0.05650 | 0.00000 | 13.56 | 16.60 | 10.83 | 0.04 | 0.15 | 508 | — | — | — | — | — |

Construct s: model object creation. Exported formats load lazily, so their first predict includes loading and Core ML compilation. Kept anchors: anchors whose reference (T32) class score is at least 0.25, the predict confidence threshold. The all-anchor columns include low-confidence anchors that NMS discards.
