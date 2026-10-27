# YOLO evaluation protocol — October 15, 2026

## Data, selection and final freeze

Prepared VisDrone2019-DET splits contain 6,471 train images for fitting, 548 validation images for selection/comparisons, and 1,610 test-dev images reserved for one final assessment after settings are frozen. Test-challenge is outside the project. Preserve raw annotations and archive hashes in [setup provenance](../reports/setup-receipt.json). Never train on validation/test-dev or use test-dev to select resolution, epoch, threshold or checkpoint.

Both matched full-data runs completed 20 epochs. The frozen accuracy-oriented candidate is **YOLO11n at 640 pixels, validation-selected best checkpoint epoch 20**. The 320 model also trained 20 epochs and selected epoch 16. Selection uses highest full-validation Ultralytics mAP50–95. Installed Ultralytics 8.4.163 detection fitness weights only mAP50–95; embedded checkpoint fitness/epoch and CSV maxima were checked in [verification](../reports/resolution-comparison-20261015-verification.json). No exact top-score tie required a tiebreaker. The one-time test-dev model pass has now executed; final JSON export failed and the retained claim prevents an automatic rerun.

The frozen final request was confidence 0.001, NMS IoU 0.7, max_det 300, CPU, two numerical threads and the 640 best checkpoint. Installed Ultralytics automatically resolved the final cap to 461, violating the requested cap; training-time validation resolved to 902 for both runs. Preserve and disclose this deviation; see the [runtime-cap erratum](../reports/metric-protocol-correction-2026-10-15.md). Final assessment should report Ultralytics metrics and preserve prediction/config/hash evidence. Do not tune after viewing test-dev results. If official benchmark metrics are required, run the official toolkit separately with original annotations and label its settings distinctly; it has not been run here.

## Matched training experiment

[640 config](../configs/baseline.yaml) and [320 config](../configs/resolution320.yaml) preserve the original recipes and planning comments. Their full runs are now complete, as established by [640 receipt](../outputs/overnight-640-20261014/receipt.json) and [320 receipt](../outputs/overnight-320-20261014/receipt.json). The resolved configurations differ only in resolution and run-specific paths; data YAML contents are identical.

Both use pretrained YOLO11n, seed 401, batch 2 / nominal batch 2, 20 epochs, AdamW lr0 0.000714, momentum 0.9, weight decay 0.0005, final learning-rate factor 0.01, identical warmup/augmentation and close_mosaic 0. Validation runs each epoch. Patience 100 prevents early stop within the fixed budget. Numerical CPU threads are two; installed Ultralytics forces CPU data-loader workers to zero. [Bounded execution](bounded-training.md) retains resource/deadline controls, logs and hashed best/last checkpoints. Epoch-level YOLO checkpoint recovery does not guarantee exact stochastic continuation.

640 validation mAP50–95 was 0.14850 versus 0.05669 at 320. Training wall time was 5 h 58 min 56 s versus 1 h 48 min 4 s. Both completed normally, without resource stops. Pilot throughput projections remain historical planning evidence; full measured times supersede them for these runs. Full-budget completion does not establish convergence: 640 peaks at epoch 20, the final epoch. A single seed limits claims about small differences and uncertainty.

The [controlled experiment/improvement cycle](../reports/resolution-experiment-cycle-2026-10-15.md) explains the hypothesis, settings, evidence, speed/accuracy tradeoff and freeze. This single experiment supplies the required cycle; additional long training is optional.

## Fixed-threshold validation diagnostics

Both selected checkpoints were analyzed on all 548 validation images / 38,759 GT boxes. Predictions use confidence **0.25**, NMS IoU 0.7 and max_det 300. This interpretability threshold is separate from standard Ultralytics confidence 0.001; these metrics are not interchangeable.

For each image, process predictions by descending confidence and match the highest-IoU unused same-class GT at IoU >=0.5. Each GT and prediction can participate only once. Group GT by reconstructed original-image area: small <32² pixels, medium >=32² and <96², large >=96². Count unmatched GT as misses and unmatched predictions as false positives. This greedy rule is not maximum-cardinality matching. Small-object recall measured 23.26% at 640 versus 6.91% at 320.

Per-class errors and deterministic difficult-case examples are in the [validation report](../reports/validation-analysis-20261015.md). Raw prediction caches retain image/label/checkpoint/config-source hashes; pure cached analysis reproduces matching without model inference. [Analysis commands and tests](validation-analysis.md) explain the E2E duplicate/class/threshold/area/empty-case acceptance fixture.

Matched latency uses the same first 32 sorted validation images at each resolution, one-image filepath decoding/preprocessing/inference/NMS, two numerical threads, one unmeasured predictor setup call and three warmups. Median wall latency was 22.33 ms at 640 and 8.12 ms at 320. Individual times are retained; small-subset, cache and sequential-order effects limit generalization.

## Metric distinction

Converted labels omit category 0 / ignored regions and category 11 / others. Ultralytics computes precision, recall and mAP on those ten-class labels. The official VisDrone toolkit instead removes detections matching ignored regions/others before AP/AR calculation and permits up to 500 detections per image; training-time validation resolved to max_det 902, final test-dev to 461, and direct-predict diagnostics retained 300. Fixed-threshold unmatched predictions can therefore include ignored-region detections. Label all built-in scores **Ultralytics validation metrics** and error counts **validation diagnostics**, never official VisDrone challenge AP or leaderboard-comparable scores.

Sources retained from the setup protocol: [Ultralytics VisDrone conversion](https://docs.ultralytics.com/datasets/detect/visdrone/), [Ultralytics metrics](https://docs.ultralytics.com/guides/yolo-performance-metrics), [official VisDrone toolkit ignored-region rule](https://github.com/VisDrone/VisDrone2018-DET-toolkit/blob/master/README.md), [official AP/AR routine](https://github.com/VisDrone/VisDrone2018-DET-toolkit/blob/master/evalDET.m).

## Final execution and recovery

Test-dev has now been processed once. The library resolved cap 461 contrary to frozen requested 300; JSON export then failed. The original receipt stays partial and claim stays used. [Final evidence](../reports/final-test-dev-2026-10-15.md) distinguishes original rounded log metrics and approximate cached reconstruction under actual and predeclared caps. No model rerun or final-guided tuning occurred. Current export/cap repairs were not rerun.
