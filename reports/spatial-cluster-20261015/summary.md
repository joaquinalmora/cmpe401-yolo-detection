# Cached filename-prefix uncertainty

All548paired exposed validation images,76filename-prefix proxies. Post-hoc exploratory10000paired cluster resamples/seed422, conditional on the fixed checkpoint/caches/recorded timings. No new inference or selection.

| Contrast | Point | Percentile95% interval | Undefined replicates | Leave-one-prefix-out range |
| --- | ---: | ---: | ---: | ---: |
| Small recall change (pp) | +8.57 | [+7.59, +9.46] | 0 | [+8.32, +8.77] |
| Large recall change (pp) | -1.78 | [-3.80, +0.21] | 0 | [-2.34, -1.31] |
| FP per image change | +2.858 | [+2.166, +3.699] | 0 | [+2.688, +2.970] |
| 960 / 640 mean latency | 1.989x | [1.954x, 2.024x] | 0 | [1.983x, 1.997x] |

Recall uses confidence≥0.25/same-classIoU≥0.5, small originalpixelarea<1024 and large≥9216. Pooled object counts are resampled inside intact pairedprefixes; each latency statistic is a ratio of sums of per-image means of the three recorded repetitions. No macro-averaged group recalls or per-image ratios. Undefined zero-support replicates are counted without redrawing.

Before computing intervals the analysis exactly reproduced small6199→8478/26586, large886→867/1068, FP7631→9197 and latencyratio1.9888766678. Full leave-one-prefix-out values and extrema are in results.json.

The original−2percentagepoint large-recall tolerance and4xlatency ceiling remain contextual engineering thresholds. This post-hoc analysis is not a formal noninferiority test, independent confirmation, AP uncertainty or run-to-run latency uncertainty. Prefixes are unverified scene proxies. Converted labels omit official ignored/other handling; these are not official VisDrone challenge metrics. No test-dev access, new checkpoint, newresolution or retuning follows.

Supervised cached-analysiswall2.48s, sampledpeak0.913GB, charged to unchanged sharedbudget. Existing model results remain intact.

[Frozen protocol](../../docs/spatial-cluster-uncertainty.md) · [All outcomes](results.json) · [Cached verification](verification.json) · [Original full-validation report](../spatial-confirm-20261015/summary.md).

![Prefix-proxy percentile intervals](prefix-intervals.png)

[Independent audit and scientific interpretation](interpretation.md) verifies the intervals and explains why the large-object tolerance remains unresolved.
