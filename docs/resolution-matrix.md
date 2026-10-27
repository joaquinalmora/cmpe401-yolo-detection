# Optional validation resolution matrix

This exploratory validation-only study crosses training resolution (320 / 640) with inference resolution (320 / 640), using each run's **LAST epoch-20 checkpoint**. It holds training dose at 20 epochs and isolates inference-resolution changes within a fixed checkpoint. It is separate from the earlier deployment comparison, which used validation-selected best checkpoints (640 epoch 20, 320 epoch 16). No training or optimizer updates occur.

Checkpoint SHA256 values are fixed in the runner: 640 last `e597b7bb0ffb5f112b4fd5a1fcaeb21ccc8bc3496f6519dcd8ca23af465a38d1`; 320 last `26689fbac66c455477f2219e26195230c553a5d8b0f9e492cf8e0c0027bc18f3`. Local training receipts must agree, and loaded checkpoint metadata must show zero-based epoch 19. A freeze written before the model passes retains checkpoint/receipt/runner hashes and sorted validation image/label hashes. The worker rechecks input hashes.

All four cells use confidence 0.001, NMS IoU 0.7, **enforced actual max_det 902**, batch 2, CPU and two numerical threads. The cap callback executes on every validation batch after initialization, before NMS. Actual resolved settings are exported. This matches the resolved cap used for both original training-time validation runs. No model or data is downloaded; Python socket connections and automatic dependency installation are disabled, and GPU visibility is disabled.

The model QA verifies all four geometry caches, exact smoke image identities and GT counts, finite float32 boxes, offset consistency, and equality of prediction count with saved AP statistics. Existing QA caches can be checked without inference via `tests/e2e_resolution_matrix.py --verify <QA-output-directory>`.

Guard-only verification:

```sh
.venv/bin/python -B tests/e2e_resolution_matrix.py
```

Four-cell model QA uses exactly the four existing smoke validation images; launch only with the heavy-compute slot:

```sh
.venv/bin/python -B tests/e2e_resolution_matrix.py --model-qa
```

After review, the production command uses all 548 validation images and a fresh directory:

```sh
.venv/bin/python -B resolution_matrix.py --output outputs/resolution-matrix-full-20261015
```

The independent supervisor covers all four sequential cells with a 600-second wall cap and sampled 3 GB process-tree RSS limit. Sampling is every 0.2 seconds; termination allows two seconds before forced kill. Partial evidence is retained with honest per-cell and aggregate statuses. Existing outputs are refused. No final-assessment claim is created, read or changed.

Each cell additionally saves `detections.npz`, a compact full-float32 unrounded original-pixel cache: `pred_boxes` (N×4 xyxy), `pred_confidence` (N), `pred_classes` (int64 N), `gt_boxes` (M×4 xyxy), `gt_classes` (int64 M), `pred_offsets` / `gt_offsets` (int64 image-count+1), `image_names` (Unicode basenames) and `original_shapes` (int64 height,width). Image i uses offsets[i]:offsets[i+1]. Predictions and GT are scaled back using the installed validator geometry helpers on cloned boxes before the standard update_metrics path receives the original tensors. Cache hashes and geometry/schema descriptions appear in metric/metadata exports. This enables later confidence, class, area and localization analysis without another model call.

Each cell saves unrounded TP arrays across IoU 0.50:0.05:0.95, confidences, predicted classes and target classes in `stats.npz`, plus target-image arrays and names/IoU metadata. A narrow validator subclass snapshots the statistics immediately before installed `get_stats` processes and clears them. `save_json=False` avoids optional COCO JSON metric processing. Per-class values, precision/recall/mAP, speeds, wall time, resolved cap/settings, versions and statistics hashes are retained in `metrics.json`; supervisor/freeze hashes bind the run.

To independently recompute AP from a cell's saved arrays with the recorded installed Ultralytics version:

```python
import numpy as np
from ultralytics.utils.metrics import ap_per_class
stats = np.load('outputs/resolution-matrix-full-20261015/train320-infer640/stats.npz')
results = ap_per_class(stats['tp'], stats['conf'], stats['pred_cls'], stats['target_cls'], plot=False)
ap = results[5]
print('mAP50', ap[:, 0].mean(), 'mAP50-95', ap.mean())
```

Keep the fixed-cap matched comparisons and uncertainty limits explicit. These are single-seed converted-label Ultralytics validation metrics, not official VisDrone challenge AP; ignored-region/others handling and the cap differ from the official toolkit. This optional study is not a fresh final assessment and does not justify retuning after final data exposure.
