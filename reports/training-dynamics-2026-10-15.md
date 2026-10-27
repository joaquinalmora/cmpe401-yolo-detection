# YOLO training and validation loss histories — October 15, 2026

Both matched runs completed 20 epochs. These figures plot all logged training and validation box, classification and distribution-focal-loss components, satisfying the brief’s Part II request for training-versus-validation loss curves. The [receipt](loss-history-20261015-receipt.json) retains all 20 history rows per run and source/figure hashes. No new model execution was needed.

## 640-pixel history

![Training and validation losses at 640 pixels](figures/loss-history-640-20261015.png)

| Component | Train epoch 1 → 20 | Validation epoch 1 → 20 |
| --- | ---: | ---: |
| Box | 2.1166 → 1.6407 | 2.0482 → 1.5323 |
| Classification | 2.1998 → 1.2299 | 1.8879 → 1.1350 |
| DFL | 1.0604 → 0.9127 | 1.0521 → 0.9031 |

## 320-pixel history

![Training and validation losses at 320 pixels](figures/loss-history-320-20261015.png)

| Component | Train epoch 1 → 20 | Validation epoch 1 → 20 |
| --- | ---: | ---: |
| Box | 2.8714 → 2.1920 | 2.7025 → 2.0629 |
| Classification | 2.4266 → 1.5428 | 2.0287 → 1.3932 |
| DFL | 1.0021 → 0.8601 | 0.9430 → 0.8437 |

## Interpretation and limits

All three components decline over the recorded budget in both runs. There is no sustained pattern of decreasing training loss with increasing validation loss in these histories. This does not prove convergence or rule out every form of overfitting. Training uses augmentation and different batch distributions, while validation uses a distinct data distribution and EMA checkpoint; absolute train/validation loss gaps alone do not diagnose generalization.

The 640-pixel mAP50–95 is best at its final epoch, so the 20-epoch budget has not demonstrated convergence. The 320-pixel run peaks at epoch 16 and finishes slightly lower; that single-seed change is insufficient to establish overfitting. Capacity underfitting cannot be established from these curves alone. Data scale, tiny objects, class imbalance, model capacity and optimization budget are possible contributors requiring controlled experiments, not explanations measured by this plot.

Training-time validation used effective max_det 902 in both runs; see the [protocol correction](metric-protocol-correction-2026-10-15.md). Loss histories and metric caps are separate aspects of the evaluation.

Reproduce the figures without models using `.venv/bin/python -B plot_learning_curves.py`. PNG/SVG assets and compact histories live under reports so the results can accompany the repository even when raw outputs are excluded.
