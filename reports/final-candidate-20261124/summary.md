# New final candidate: YOLO11s at 960 pixels

Four models trained on a free Kaggle T4 were compared on VisDrone **validation**, and the highest score was chosen as the new final candidate under the [reviewed protocol](../../docs/versions-and-final-20261123.md). The choice was [committed](selection.json) before test-dev was scored. The chosen model was then scored once on **test-dev** (1,610 images), behind a claim file that refuses a second pass.

## Selection on validation

| Final-epoch checkpoint | Image size | Validation mAP50–95 |
| --- | --- | --- |
| **YOLO11s** | **960** | **0.2829** |
| YOLO26s | 640 | 0.2254 |
| YOLOv8s | 640 | 0.2239 |
| YOLO11s | 640 | 0.2208 |

Training at 960 pixels added far more than switching versions at 640. This agrees with the earlier [spatial-detail study](../spatial-confirm-20261015/summary.md): VisDrone's objects are small, and more pixels help. The 960 run completed 100 of 100 epochs in 6.1 hours, with MuSGD at learning rate 0.01, the same as the other runs.

## Single test-dev pass

| Test-dev, scored once each | mAP50–95 (cap 300) | mAP50–95 (cap 902) | mAP50 (cap 902) | Precision | Recall |
| --- | --- | --- | --- | --- | --- |
| October final: YOLO11n at 640 | 0.1223 | — | — | 0.342 | 0.256 |
| **New final: YOLO11s at 960** | **0.2157** | **0.2181** | 0.3784 | 0.508 | 0.409 |

Cap 902 is the primary setting and matches validation. Cap 300 matches how the October result was recorded. At the matched cap, the new candidate scores 0.093 higher (1.76×). The decision to try a new final was made after the October number was known, so the two are reported side by side as separately frozen candidates, and neither is presented as the better pick. Test-dev scores below validation (0.218 vs 0.283), which is expected: validation was used to choose among the four.

## Deployment cost on an Apple M4

| | PyTorch, 2 CPU threads (median) | Core ML FP16, Neural Engine (median) | Neural Engine mAP50–95 (validation) |
| --- | --- | --- | --- |
| YOLO11s at 640 | 65.9 ms | 9.8 ms | 0.2205 |
| **YOLO11s at 960** | 151.6 ms | **23.1 ms** | **0.2808** |

At 960 pixels the model processes 2.25 times as many pixels per image, and Neural Engine latency rises from 9.8 to 23.1 ms. That is about 43 images per second, still above a 30 fps video rate. The export keeps 99.2% of the PyTorch validation accuracy. The 640 numbers come from the [version comparison](../versions-20261123/summary.md) session, not the same session as the 960 timing.

## Limits

- One seed per model.
- Test-dev is not the brief's `testset-challenge`, whose labels sit behind the VisDrone evaluation server. No claim is made about class ranking.
- These numbers use Ultralytics' evaluator, not the official VisDrone toolkit.

[Selection record](selection.json) · [Test-dev scores](test-dev-scores.json) · [Test-dev claim](test-dev-claim.json) · [Validation score at 960](validation-score-960.json) · [Kaggle receipt](kaggle-receipt-960.json) · [Training history](training-history-960.csv) · [Edge benchmark](edge-960.json)
