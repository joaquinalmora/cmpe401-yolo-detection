# Spatial-detail validation pilot — October 15, 2026

Selected for a separately frozen full-validation comparison: **full960**. This choice uses only the prespecified pilot gate; it is not a new final assessment.

| Condition | mAP50 | mAP50–95 | Small recall | Large recall | Mean ms/image | Cost / F640 | Advances |
|---|---:|---:|---:|---:|---:|---:|---|
| full640 | 0.2225 | 0.1234 | 24.714% | 85.455% | 46.18 | 1.00× | reference |
| full960 | 0.2891 | 0.1595 | 34.579% | 90.909% | 91.00 | 1.97× | yes |
| full1280 | 0.2888 | 0.1592 | 37.435% | 85.455% | 156.37 | 3.39× | yes |
| tiles | 0.2900 | 0.1624 | 39.668% | 89.091% | 208.85 | 4.52× | no |

Gate: gain ≥0.02 mAP50–95 or ≥5 percentage points small-object recall; mean complete-pipeline latency ≤4×F640; large-object recall loss ≤2 percentage points. At most one qualifier advances, highest AP then lower latency. These are exploratory practical criteria, not significance claims.

![Quality and measured latency](spatial-detail.png)

All methods use the same epoch20 checkpoint, square preprocessing, batch1, CPU2, confidence0.001, per-view class-aware NMS0.7 and effective per-view/final max_det902. Tiling recomputes full640 context plus four tile640 views each pass, translates once and applies the same final merge as full-frame conditions. No edge-box rejection or outcome-selected threshold was added. Each condition retains its first measured pass for quality, all per-view/merged full-precision caches and96pipeline timings (three passes for each32images). Warmups24+measured768=792explicit prediction calls. Timing includes decode/crops/preprocess/inference/restore/merge, excluding metrics/export. Full control runtime also includes setup and warmup.

Worker completed normally in 93.26s, peak sampled RSS 970.5MB, within600s/3GB and charged to the shared budget. Four-arm real-model E2E passed before production. Independent cached verification reproduces the exact32-prefix manifest, original GT labels, AP from saved statistics, all latency aggregates, gate/selection, and size-recall/false-positive counts through the existing separate error analyzer.

The32images are one per hash-selected filename prefix, a grouping proxy rather than verified independent scenes. This equal-group sample is not representative of image-weighted whole-validation performance. It reuses exposed development data. Converted labels exclude ignored/others; AP and size recall are not official VisDrone challenge metrics. Small/medium/large support, per-class AP, false positives, cap saturation, crop-edge counts, paired latency ratios and every condition remain in cached receipts. There is no fresh test-dev scoring, training, model download, SOTA or generalization claim.

Next: if a condition qualifies, freeze one paired F640-versus-selected comparison over all548validation images under the remaining shared budget. Keep test-dev closed. If none qualifies, retain this negative/tradeoff result and do not expand a blind tiling grid.

[Frozen protocol](../../docs/spatial-detail-pilot.md) · [Verification](verification.json) · [All metrics](results.json) · [Raw caches and control receipt](../../outputs/spatial-detail-20261015/). Recreate this report without inference with `.venv/bin/python -B report_spatial_detail.py`.
