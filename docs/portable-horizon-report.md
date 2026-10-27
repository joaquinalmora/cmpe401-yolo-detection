# Replot the forty-epoch result from a source copy

The completed horizon study has a compact [retained history](../reports/portable-horizon-20261027/history.json): all80logged TRAIN/development rows for the640and320pixel trajectories. It carries epoch, recorded mAP50/mAP50–95 and all three training/validation losses. It includes no images, targets, predictions, checkpoint weights or operational ledger. No ignored `outputs/` artifacts are needed to replot it.

From this project's source root, using Python3.12 and Matplotlib from the existing locked environment:

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/python -B plot_retained_horizon.py \
  --history reports/portable-horizon-20261027/history.json \
  --output outputs/horizon-replot-NEW
```

Use a fresh output directory. The standalone CLI also works after copying just that script and the JSON to another project directory: its only plotting dependency is Matplotlib and its ordinary dependencies. It never imports Torch, TensorFlow, Ultralytics or the historical execution engine. An output must be below the copied script's `outputs/` or `reports/` directory. Existing output directories, missing/reordered epochs, incomplete loss columns, nonfinite numbers and out-of-range AP are refused.

The command writes PNG/SVG AP and loss figures, a fixed20/40endpoint table, full-precision endpoint arithmetic, the exact input bytes and hashes. All80history rows remain available, rather than selecting favorable epochs. The two predetermined endpoint gains reproduce+1.2357and+0.6646APpercentage points. [Actual regenerated figures and table](../reports/portable-horizon-20261027/figures/summary.md).

## What is verified

The [extraction receipt](../reports/portable-horizon-20261027/extraction.json) binds the exact two original `result.json` hashes to the already retained [October24verification](../reports/convergence-study-20261024/verification.json). The separate [one-time extraction source](../reports/portable-horizon-20261027/extract_history.py) shows the selected fields and refuses changed original bytes. That extractor needs this machine's ignored run files; source-clone replotting does not. The portable plot receipt fingerprints the compact input and script and records the declared original hashes. It does not independently prove the original model execution or recompute AP from detections.

[Process E2E receipt](../reports/portable-horizon-20261027/e2e.json) retains six subprocess cases: relocated plotting with denied model imports and independently known endpoint arithmetic, overwrite preservation, and incomplete/reordered/nonfinite/out-of-range history refusals. The independent fixture is explicitly synthetic. RED and intermediate failures remain under local outputs.

## Preserve the interpretation

These are single-seed, repeatedly exposed development measurements within two new40epoch schedules. Their learning-rate schedules differ from the historical20epoch recipes from the start, so this is not an isolated extra-twenty-epoch effect. Train and validation loss aggregation/augmentation differ. Flattening does not establish convergence or a performance ceiling. The figures neither change the original final candidate nor authorize test-dev access, inference, another fit or best-epoch substitution. See the [original interpretation](../reports/convergence-study-20261024/interpretation.md). No publication or submission has occurred.
