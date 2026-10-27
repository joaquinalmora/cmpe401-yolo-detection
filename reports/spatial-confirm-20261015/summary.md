# Full-validation spatial-detail follow-up — October 15, 2026

The frozen 960-pixel setting changes converted-label validation mAP50–95 by **+0.03296** at **1.99×** the mean complete-pipeline latency of 640. This quantifies the pilot-selected setting over all 548 validation images. It is exploratory development evidence, not an independent final confirmation.

| Fixed setting | mAP50 | mAP50–95 | Small recall | Large recall | Mean ms/image | Median ms/image |
|---|---:|---:|---:|---:|---:|---:|
| full640 | 0.23128 | 0.13176 | 23.317% | 82.959% | 45.48 | 45.36 |
| full960 | 0.28300 | 0.16472 | 31.889% | 81.180% | 90.45 | 93.44 |

![Quality and paired latency](spatial-confirmation.png)

Small-object support is 26586 boxes; large-object support is 1068. Small recall changes +8.57 percentage points; large recall changes -1.78. Size recall uses confidence .25, same-class IoU .50 and original-pixel area thresholds. Per-class AP/support and false positives are retained in results.json and the independent diagnostics. These are not official size-specific AP scores.

False positives per image at confidence .25 increase from 13.93 to 16.78. Paired large-object diagnostics identify 45 newly missed objects and 26 newly matched objects: 19 fewer matches net. The large-recall drop narrowly satisfies the prespecified descriptive two-point tolerance; it does not establish noninferiority. [Paired large-object transitions](large-object-transitions.json).

The checkpoint, conditions and settings were frozen from the separately verified 32-prefix pilot before this follow-up. No new choice is made from these results. Both conditions use the same epoch-20 weights, square preprocessing, batch1, CPU2, confidence .001, class-aware NMS .7 and actual per-view/final cap 902. Each image has three measured passes per condition, alternating order. Six warmup and 3,288 measured predictions total 3,294 explicit calls. The first measured pass supplies quality caches; all timings remain recorded. The complete pipeline includes image decode and preprocessing through final NMS; cache export and metric calculation are excluded. Each image receipt was committed atomically, then final aggregates written once.

The worker completed in 252.63s, peak sampled RSS 1644.8MB, within its 600-second/3GB ceiling and charged to the shared ledger. Paired and four-condition real E2E passed first. Independent cached verification checks all source hashes, original labels, per-image/aggregate consistency, AP statistics, area recalls/false positives and all 1,644 timings per condition.

The 548 images include all 32 pilot images and historically exposed validation cases. Filename prefixes provide 76 grouping proxies, not verified independent scenes. No unclustered box/image significance claim is made. Converted labels omit ignored/others and differ from official VisDrone challenge evaluation. No test-dev was reopened, no detector was trained or downloaded, and no SOTA claim follows. Historical batch2 rectangular validation metrics are not interchangeable with this controlled square batch1 comparison.

Next: retain 960 as the measured development tradeoff, document failure cases, and prioritize the planned time-series references. Do not open another blind resolution/tile grid or choose a new setting from these outcomes. Fresh external/source-held-out evaluation requires a separately frozen protocol; existing final receipts stay intact.

[Frozen follow-up](../../docs/spatial-confirmation.md) · [Pilot and selection](../spatial-detail-20261015/summary.md) · [Verification](verification.json) · [All metrics](results.json) · [Raw receipts](../../outputs/spatial-confirm-20261015/). Recreate from caches with `.venv/bin/python -B report_spatial_confirm.py`.
