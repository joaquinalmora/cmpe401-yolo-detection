# YOLO final test-dev assessment — October 15, 2026

One frozen YOLO11n 640 checkpoint (validation-selected epoch 20) evaluated all **1,610 test-dev images / 75,102 converted GT boxes**. The model pass finished, but final JSON export failed on a NumPy integer. Original predictions, plots, executed-source snapshot, freeze, durable claim and partial execution receipt are preserved. **No model rerun or tuning followed these results.**

## Final evidence and protocol deviation

The library automatically changed requested max_det 300 to 461 during standalone validation. Both training-time resolution comparisons used 902; direct-predict error diagnostics used 300. These are separate measurement protocols. [Runtime-cap correction](metric-protocol-correction-2026-10-15.md).

The original log prints rounded aggregate precision 0.342, recall 0.256, mAP50 0.221 and mAP50–95 0.123. Full-precision in-memory metrics were lost at export. The results below were reconstructed from the saved original-pixel predictions and hash-checked converted labels using the installed matching/AP routines, with **zero additional model inference**.

| Cached reconstruction | Precision | Recall | mAP50 | mAP50–95 | Retained predictions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Predeclared cap 300, primary protocol reconstruction | 0.3420 | 0.2561 | 0.2179 | 0.1223 | 479,835 |
| Actual library cap 461, diagnostic reconstruction | 0.3418 | 0.2562 | 0.2214 | 0.1235 | 730,747 |

The cap 300 reconstruction retains the highest-confidence 300 post-NMS detections per image from the original cache; it implements the limit frozen before test-dev was accessed. This is recovery of the predeclared protocol, not a limit selected for a better final score. Installed NMS applies max_det by truncating its retained index list (`utils/nms.py`, line 163). The original cache retains 730,747 detections; cap 300 retains 479,835.

Both reconstructions use boxes rounded to 0.001 pixel and scores rounded to 0.00001. Original-pixel label geometry can differ slightly from the original letterboxed tensors, and rounding/ties can alter final digits. Treat these as **approximate cached reconstructions**, not exact recovered in-memory numbers. Keep the original rounded log values separately. The new serializing/cap-enforcing evaluator fixes were not run again on test-dev.

## Per-class results at the predeclared cap

| Class | GT boxes | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: |
| pedestrian | 21,006 | 0.1759 | 0.0637 |
| people | 6,376 | 0.0731 | 0.0221 |
| bicycle | 1,302 | 0.0345 | 0.0112 |
| car | 28,074 | 0.6277 | 0.3793 |
| van | 5,771 | 0.2737 | 0.1724 |
| truck | 2,659 | 0.2191 | 0.1388 |
| tricycle | 530 | 0.0811 | 0.0416 |
| awning-tricycle | 599 | 0.0851 | 0.0459 |
| bus | 2,940 | 0.4374 | 0.2877 |
| motor | 5,845 | 0.1713 | 0.0599 |

Car and bus detection are substantially stronger than bicycle/people detection. This final descriptive result does not authorize tuning on test-dev. Single-seed training, a 20-epoch budget and continued validation improvement at the final epoch limit convergence and uncertainty claims.

![Original final-pass normalized confusion matrix](figures/final-confusion-actual-cap461-20261015.png)

The confusion plot is from the original 461-cap pass, not the 300-cap reconstruction, and uses its own confusion-matrix matching/threshold conventions. It is not the same operating point as reported aggregate precision/recall.

## Resources and reproducibility

Original pass including startup, integrity and failed export: **80.01s**, peak sampled tree RSS **1.029GB**, no resource stop. Cached recovery of both protocols: **11.81s**, peak sampled tree RSS **1.050GB**. Both used independent 600s / 3 GB supervision and two numerical CPU threads.

[Verification](final-test-dev-20261015-verification.json) checks freeze/source/checkpoint/cache/claim hashes and counts. [Cached-recovery code](../recover_cached_ap.py) and [known-box public CLI E2E](../tests/e2e_cached_ap.py) reproduce AP without loading a model. Retained TP/confidence/class/AP arrays permit repeatable analysis.

```sh
.venv/bin/python -B recover_cached_ap.py --predictions outputs/final-test-dev-640-20261015/evaluation/predictions.json --integrity outputs/final-test-dev-640-20261015/dataset-integrity.json --data-root data/VisDrone --output outputs/final-cached-reproduction --max-det 300
```

Use a fresh output path. Do not remove the durable claim or rerun `score_final.py` to conceal the partial receipt. Original [receipt](../outputs/final-test-dev-640-20261015/receipt.json), [log](../outputs/final-test-dev-640-20261015/worker.log), [actual-cap reconstruction](../outputs/final-test-dev-640-20261015/recovery/actual/metrics.json) and [predeclared-cap reconstruction](../outputs/final-test-dev-640-20261015/recovery/cap300/metrics.json) remain separate.

All reported AP values are **Ultralytics converted-label final test-dev results/reconstructions, not official VisDrone challenge AP**. Ignored regions/others handling differs, as do detection limits versus the official 500. The 20-epoch 640-versus-320 controlled experiment and its improvement-cycle analysis are complete; further long training is optional. Source, reports, shareable figures, frozen configuration/provenance and reproduction instructions are prepared for human review; [readiness checklist](../docs/submission-checklist.md). A full clean-clone retraining remains unverified. Publication and submission are unperformed human steps.
