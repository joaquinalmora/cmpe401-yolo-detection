# Metric protocol correction — October 15, 2026

**Requested max_det 300 was automatically changed by installed Ultralytics 8.4.163 during metric validation.** The original configs, frozen request, receipts and earlier verification JSON record requested settings and remain intact. They do not prove the resolved runtime cap. This correction changes documentation, not the experiment or its evidence.

| Measurement | Requested cap | Resolved runtime cap | Evidence |
|---|---:|---:|---|
| 640 training-time validation | 300 | 902 | training log line 50 |
| 320 training-time validation | 300 | 902 | training log line 48 |
| One-time final test-dev validation | 300 | 461 | final worker log line 10 |
| Fixed-threshold direct-predict validation diagnostics | 300 | 300 | direct prediction source; no validator auto-adjustment |

Both resolution runs remain internally comparable: the same automatic rule raised both validation caps to 902, based on maximum train-image count 902 and validation count 317. Their accuracy metrics and selected epochs remain the recorded results. Final assessment used a different cap, 461, based on the test-dev maximum. A validation-to-final difference therefore includes both split and cap changes; it is not a strictly identical-cap comparison.

The final runtime adjustment violates the requested frozen cap 300. Disclose this deviation explicitly. Test-dev has already been processed; retain the one-time claim and original partial receipt/export-failure evidence. Do not silently revise the freeze, remove the claim, or rerun a model to conceal the discrepancy. Cached-prediction recovery is now complete: [both approximate reconstructions and their limitations](final-test-dev-2026-10-15.md). This does not restore the lost full-precision in-memory export or repair the original runtime cap.

## Installed-source evidence

In installed `.venv/lib/python3.12/site-packages/ultralytics/models/yolo/detect/val.py`, `DetectionValidator._check_max_det` (lines 66–97) computes the maximum label count across supplied datasets. When the observed count exceeds the requested value and `args.max_det == DEFAULT_CFG.max_det` (300), lines 91–93 replace it with that count. An explicit request equal to the default is therefore treated as eligible for automatic adjustment.

Training invokes this check in `models/yolo/detect/train.py` line 215 with train/validation datasets. Standalone validation invokes it in `models/yolo/detect/val.py` line 121 for the evaluated split. The logs state the actual changes:

- [640 training log](../outputs/overnight-640-20261014/training.log), line 50: `Setting max_det=902` (train 902, val 317).
- [320 training log](../outputs/overnight-320-20261014/training.log), line 48: `Setting max_det=902` (train 902, val 317).
- [Final worker log](../outputs/final-test-dev-640-20261015/worker.log), line 10: `Setting max_det=461` (test 461).

Direct diagnostics call `YOLO.predict`, not `YOLO.val`. Installed `models/yolo/detect/predict.py` lines 54–60 passes `self.args.max_det` directly to NMS; no dataset-count validator check is invoked. The diagnostic cache records max_det 300, and the diagnostic CLI supplies 300. Thus the fixed-threshold diagnostic method remains confidence 0.25 / NMS IoU 0.7 / cap 300. This source audit made no model calls or test-dev reruns.

## Reporting limits

Report training-time scores as **Ultralytics validation metrics, resolved max_det 902**; final scores as **Ultralytics converted-label final test-dev metrics, resolved max_det 461**, with the frozen-request deviation. Direct-predict errors remain **validation diagnostics, max_det 300**. All differ from official VisDrone challenge AP: ignored-region/others handling is different and the official toolkit uses up to 500 detections per image. The auto-adjustment warning itself does not establish official benchmark validity.

Earlier [baseline verification](baseline-640-20261015-verification.json) and [resolution verification](resolution-comparison-20261015-verification.json) are preserved historical checks. Their configuration-equivalence checks establish requested settings and matched resolutions; they did not detect this runtime mutation. The present erratum supersedes claims that all measured metric passes retained cap 300.

## Cached recovery complete

The [final report](final-test-dev-2026-10-15.md) preserves the original partial execution and documents approximate actual-cap 461 reconstruction (mAP50–95 ≈0.1235) and predeclared-cap 300 reconstruction (≈0.1223). Confidence-order truncation implements the prior request without another model call or test-guided limit selection. Rounded exports and original-pixel geometry cannot recover internal digits exactly. Validation cap 902 remains distinct.
