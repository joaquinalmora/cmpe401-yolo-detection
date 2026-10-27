# Frozen paired full-validation follow-up — October 15, 2026

The independently verified 32-prefix pilot selected full960: mAP50–95 +0.03608, mean latency 1.97 times baseline, small recall +9.86 percentage points, and the large-recall guard passed. Full1280 had slightly lower AP at higher latency; tiles exceeded the four-times speed limit. Fix full960 before inspecting full-validation results. No alternate resolution may be selected afterward.

Compare only full640 and full960 on all 548 converted-label validation images, sorted by filename, with the same frozen epoch-20 checkpoint. This includes the pilot sample and previously exposed validation images: exploratory development, not independent confirmation. No test-dev access, training, final-claim reset, or official challenge claim.

Preserve the pilot controls: confidence .001, class-aware NMS IoU .7, effective per-view/final cap 902, square preprocessing, batch one, no augmentation, two CPU threads. Three warmups per condition; three measured repetitions per image, alternating order by image index plus repetition. Six warmup and 3,288 measured predictions total 3,294 calls. Retain first-pass predictions, all timings, original labels, matching arrays, and frozen source/input/pilot-verification hashes. Timing excludes metric calculation and exports. No further model selection from these results.

One 600-second supervised session, sampled 3 GB limit and immutable shared compute accounting. No concurrent model process, automatic restart, cap increase, dependency installation, or download. Preserve partial receipts on failure. Paired two-image E2E and four-condition regression verification precede production. Existing outputs are refused; source snapshots preserve earlier states.

The commands are implemented in spatial_confirm.py and tests/e2e_spatial_confirm.py. The supervisor uses the course time-series Python; prediction uses the existing YOLO Python. Production output is outputs/spatial-confirm-20261015. Analyze caches afterward without repeating inference. No human decision is needed for this bounded follow-up.

Prediction evidence is committed atomically per image and condition after each measured repetition. The aggregate condition cache is written once at completion. Interrupted stages retain individual image receipts even before an aggregate cache exists; never treat a partial cache as complete.
