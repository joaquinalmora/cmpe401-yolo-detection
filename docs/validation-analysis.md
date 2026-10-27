# Reproducible validation error analysis

`analyze_detection.py` uses only the 548 prepared VisDrone **validation** images. Test-dev is never loaded. It verifies the selected local best checkpoint against the source training receipt SHA256, disables Python network connections and package auto-installation, and records image/label/checkpoint/receipt/runner hashes and package versions.

```sh
.venv/bin/python -B analyze_detection.py predict --checkpoint outputs/overnight-640-20261014/train/weights/best.pt --receipt outputs/overnight-640-20261014/receipt.json --imgsz 640 --output outputs/validation-analysis-640-20261015
.venv/bin/python -B analyze_detection.py predict --checkpoint outputs/overnight-320-20261014/train/weights/best.pt --receipt outputs/overnight-320-20261014/receipt.json --imgsz 320 --output outputs/validation-analysis-320-20261015
```

Run these sequentially when the heavy-compute slot is available. Predictions use confidence **0.25**, NMS IoU 0.7, max_det 300 and two CPU numerical threads. Confidence 0.25 provides interpretable missed-detection/false-positive examples; these diagnostics are separate from standard Ultralytics validation metrics computed at confidence 0.001.

For each image, predictions are processed by descending confidence. Each prediction can match the highest-IoU unmatched **same-class** GT at IoU >=0.5. Each GT and prediction participates in at most one match. This is confidence-ordered greedy matching, not maximum-cardinality matching. Recall denominators use original-image GT box area: small <32², medium >=32² and <96², large >=96² pixels. GT coordinates come from normalized prepared labels multiplied by original width/height. Unmatched predictions count as false positives, unmatched GT as misses. JSON records per-class counts, all image errors, and the twelve images with most total errors as representative examples. The selection is intentionally difficult-case focused rather than a random quality sample.

The converted labels omit ignored regions and `others`. Detections in those regions can count as false positives here. These are **validation diagnostics**, not official VisDrone challenge AP, and must not be compared directly to challenge leaderboard metrics. Single-seed and best-checkpoint selection limitations still apply; record each selected epoch when comparing models.

Latency uses the same first 32 lexically sorted validation images for both models, one image at a time through filepath decoding/preprocessing/inference/NMS. Predictor setup uses an extra unmeasured call, then numerical threads reset to two, followed by three warmup calls. JSON retains individual wall times plus median/mean. This fixed small subset is reproducible but not necessarily representative of every validation image; cache effects and sequential measurement order can affect results.

Raw `predictions.json` embeds GT/predictions and source hashes, allowing analysis without importing Torch, Ultralytics or a model:

```sh
.venv/bin/python -B analyze_detection.py analyze --cache outputs/validation-analysis-640-20261015/predictions.json --output outputs/validation-analysis-640-reanalysis
.venv/bin/python -B tests/e2e_detection_analysis.py
```

Outputs are fresh directories. The synthetic cached E2E verifies duplicate exclusion, class mismatch, IoU threshold inclusivity, exact area boundaries, and empty GT/prediction cases, and writes a repeatable `e2e-receipt.json`. The RED run failed because the CLI did not exist before implementation. No model inference is needed for the fixture.
