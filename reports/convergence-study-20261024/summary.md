# Forty-epoch training-horizon comparison — October 24, 2026

**Complete fixed study; no new final assessment.** Both fresh trajectories completed 40 epochs. The primary contrasts compare epochs 20 and 40 within each new schedule; the forty-epoch learning-rate schedule differs from the historical twenty-epoch recipe from the beginning.

| Resolution | Epoch 20 mAP50–95 | Epoch 40 mAP50–95 | Change (percentage points) | Worker hours |
| --- | ---: | ---: | ---: | ---: |
|640|0.14991399|0.16227061|+1.2357|13.4234|
|320|0.05961345|0.06625924|+0.6646|3.5098|

![Fixed endpoints and histories](horizon-comparison.png)

The 640−320 resolution gap is 9.0301 percentage points at epoch 20 and 9.6011 at epoch 40. These are descriptive, single-seed TRAIN/validation results on the same 548 exposed validation images; they establish neither significance nor independent final improvement. No endpoint is selected after observing the curves.

![All recorded train and validation losses](loss-histories.png)

Train losses reflect augmentation and recorded training aggregation; validation losses use a different data distribution. Their absolute gap alone does not diagnose underfitting or overfitting. Original learning-rate histories and every epoch metric remain in the retained result files.

Full family charge is 63659.532/72000 seconds, including conservative QA and reporting reserve. Peak sampled RSS is 1.206/0.784 GB at 640/320. Both stages ended cleanly and the ledger is idle. No activation, resource cap, source pool or final closure was reset.

Raw same-pass endpoint predictions/targets, full-precision AP arrays, all 40-epoch histories and numbered full-float checkpoints remain local. Cached verification reconstructs fixed endpoint metrics, per-class AP means, image membership, artifact hashes and resource arithmetic with zero model calls. An independent raw-prediction reconstruction is reported separately.

This is not a pure historical extra 20-epoch effect, a seed-robust result, official VisDrone challenge AP, or proof of convergence. The original final candidate remains unchanged, test-dev remains closed, and no extra inference was performed for reporting. Do not automatically add epochs, a new seed or an architecture grid.

[Verification](verification.json) · [All endpoint metrics](results.json) · [Frozen protocol](../../docs/convergence-study-20261023.md).
