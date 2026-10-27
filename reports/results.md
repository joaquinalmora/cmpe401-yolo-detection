# Results — October 15, 2026

Both full-data YOLO11n runs completed 20 epochs. Validation diagnostics and matched CPU latency are measured. The final validation-selected candidate is **640 pixels, epoch 20**; the one final test-dev model pass completed, then summary export failed. Preserved predictions support approximate reconstruction at requested cap 300 and actual cap 461; the original partial receipt and cap deviation remain intact.

## Objective and data

The controlled experiment tests whether increasing input resolution preserves small aerial objects at acceptable CPU cost. VisDrone contains 6,471 train, 548 validation and 1,610 test-dev images. Prepared labels contain 343,204 train and 38,759 validation boxes across ten classes. Ignored regions and `others` are omitted during conversion; one degenerate train box was skipped. [Setup receipt](setup-receipt.json) retains source checksums and conversion evidence. Test-dev was not used for training, selection or diagnostics.

## Full-budget validation comparison

| Measure | 640 pixels | 320 pixels |
|---|---:|---:|
| Selected epoch / trained epochs | 20 / 20 | 16 / 20 |
| Ultralytics precision | 0.38014 | 0.23031 |
| Ultralytics recall | 0.29128 | 0.14734 |
| Ultralytics mAP50 | 0.26804 | 0.11296 |
| Ultralytics mAP50–95 | 0.14850 | 0.05669 |
| Training wall time | 5 h 58 min 56 s | 1 h 48 min 4 s |
| Peak sampled process-tree RSS | 1.192 GB | 0.790 GB |

Both runs share pretrained YOLO11n, seed 401, full split membership, batch 2 / nominal batch 2, AdamW settings, augmentation policy, 20 epochs and two CPU numerical threads. Only resolution and run-specific paths differ. Each completed 64,720 training batches. Best/last checkpoint hashes, embedded epochs and CSV selection were independently checked in the [comparison verification](resolution-comparison-20261015-verification.json). The [earlier comparison report](resolution-comparison-2026-10-15.md) preserves the first checkpoint and its then-pending work; this document and the diagnostic report supersede that pending-work list.

![Training comparison](figures/resolution-comparison-20261015.png)

Standard P/R use the pinned library’s maximum smoothed mean-F1 operating point; confidence 0.001 is candidate filtering. [Source-backed operating-point note](metric-operating-point-20261017.md).

## Error analysis and latency

At fixed confidence 0.25 and class-matched, confidence-ordered one-to-one IoU >=0.5, both models were evaluated on all 548 validation images / 38,759 GT boxes. This differs from standard Ultralytics validation at confidence 0.001.

| Diagnostic | 640 pixels | 320 pixels |
|---|---:|---:|
| Overall GT recall | 36.43% | 19.37% |
| Small recall (<32² original pixels) | 23.26% | 6.91% |
| Medium recall (32²–96²) | 63.45% | 43.96% |
| Large recall (>=96²) | 83.24% | 73.69% |
| Matched GT | 14,120 | 7,507 |
| Missed GT | 24,639 | 31,252 |
| Unmatched predictions | 7,593 | 4,846 |
| Median single-image CPU latency | 22.33 ms | 8.12 ms |

The 640 model improves small-object recall by 16.35 percentage points. Bicycle detection remains almost absent (1/1,287 GT matched at 640; 0 at 320), and 640 still misses 6,597/8,844 pedestrians. The [diagnostic report](validation-analysis-20261015.md) contains per-class counts, difficult-case overlays, prediction caches and method limits. Matched latency uses the same frozen 32 validation images, one-image filepath pipeline, two numerical threads, a setup call and three warmups. The 320 model is about 2.75 times faster on that subset; training was 3.32 times faster.

## Interpretation and limits

Use 640 for the accuracy-oriented final candidate. The [resolution cycle](resolution-experiment-cycle-2026-10-15.md) connects the resolution hypothesis to the controlled experiment and justified improvement conclusion. Both experiments used the same 20-epoch budget; the best 320 checkpoint occurred at epoch 16 and its last mAP50–95 was 0.05583. This small decline alone does not establish severe overfitting. The 640 best occurred at the last epoch, so convergence is unproven. Low recall may reflect small-object information loss, finite optimization, class difficulty or model capacity; these runs do not isolate those causes. Additional training and seeds are optional follow-up investigations.

Training-time metrics use converted ten-class labels and resolved max_det 902 for both runs; final test-dev resolved to 461 despite the frozen requested cap 300. Direct-predict diagnostics retained 300. See the [runtime-cap correction](metric-protocol-correction-2026-10-15.md). The runtime metric caps differ from the requested protocol. The official VisDrone toolkit also handles ignored regions/others and detection limits differently. Unmatched predictions may lie in ignored regions. These are **Ultralytics validation metrics and separate validation diagnostics**, not official VisDrone challenge AP. A single seed provides no uncertainty estimate. Approximate final recovery is complete and [reported with both caps](final-test-dev-2026-10-15.md); no further final model pass is warranted.

## Reproduction and remaining work

[README](../README.md), [evaluation protocol](../docs/evaluation-protocol.md), [bounded runner](../docs/bounded-training.md) and [analysis instructions](../docs/validation-analysis.md) provide commands and evidence links. Setup/smoke and throughput reports remain intact as pipeline/planning evidence rather than accuracy baselines.

Freeze: YOLO11n, 640 pixels, epoch-20 best checkpoint selected on validation mAP50–95; requested final metric settings confidence 0.001, NMS IoU 0.7, max_det 300. The final model pass executed at runtime cap 461 and failed during summary export. Its claim and partial receipt remain. Cached recovery/reporting is complete with the deviation disclosed. Remaining work is reproduction/artifact review, human approval, and separately authorized GitHub publication/Canvas submission. The documented repository is the required deliverable; no separate report or video requirement was identified in the lecture recap.

## Final assessment evidence

The one-time model pass processed all test-dev images, then failed NumPy JSON export. Original partial receipt and claim remain intact. Cached predictions recover approximate predeclared-cap 300 mAP50–95 **0.1223** and actual-cap 461 **0.1235**, without another model pass. These are converted-label reconstructions with rounding/geometry limits, not official challenge AP. [Final report](final-test-dev-2026-10-15.md) · [verification](final-test-dev-20261015-verification.json) · [artifact/reproduction review](../docs/reproduction-review.md). Later resolution/tiling development used exposed validation; it neither replaces nor independently validates the frozen final result. On that reused validation, 960 increases converted-label AP and small recall at roughly twice warm pipeline latency and more unmatched predictions; large recall falls and the exploratory interval permits deterioration beyond the earlier tolerance. [Paired tradeoff and limits](spatial-cluster-20261015/interpretation.md).

## Completed forty-epoch development extension — October 24

A separately frozen fresh family completed forty epochs at both resolutions. Within the new schedules, fixed epoch20→40 mAP50–95 was 0.149914→0.162271 at640 and 0.059613→0.066259 at320 (+1.2357/+0.6646 percentage points). All four full AP arrays were independently reconstructed exactly from cached predictions. Late histories flatten and fluctuate; these descriptive single-seed observations do not prove convergence. The historical twenty-epoch recipe used a different LR schedule from the start. The original final candidate/test-dev closure remains unchanged. [Full figures, interpretation and reproducibility limits](convergence-study-20261024/interpretation.md). Stop automatic fitting and complete author/artifact review.
