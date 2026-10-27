# Reproduction and artifact review — October 15, 2026

Local training and analysis have retained source, configurations, locked dependencies and provenance. A complete clean-clone retraining has not been executed; that would repeat hours of training. Generated data, weights and large outputs are ignored by Git. The course permits trained models **or reproduction instructions**; this deliverable follows the latter option. Local artifact links do not imply ignored files have been uploaded.

## Fresh setup and relocation

Use Python 3.12 and the locked environment instructions in the README. Run `.venv/bin/python -B prepare_data.py` to prepare public VisDrone data. Compare archive hashes/counts in the generated `data/VisDrone/provenance.json` against `reports/setup-receipt.json`.

`data/visdrone.yaml` contains the recorded absolute machine path. Preserve it and generate independent relocated copies after preparing the data:

```sh
.venv/bin/python -B prepare_reproduction_config.py --output outputs/reproduction-config
```

This creates train/validation-only `data.yaml`, `baseline.yaml`, `resolution320.yaml` and a source/generated-hash receipt in that fresh directory. Only each recipe’s dataset pointer changes; model, optimization and resolution controls remain identical. The default root is this checkout’s `data/VisDrone`; `--data-root /absolute/path/to/VisDrone` supports another prepared location. The command checks split-directory existence, not archive/image content: retain the provenance comparison above. It loads no model, starts no trainer, excludes test-dev, and refuses an existing output directory. Use the generated recipes with the bounded runner. [Relocated E2E verification](../reports/reproduction-config-e2e-20261016.json) covers paths with spaces, exact recipe preservation and refusal cases.

The bounded runner’s legacy fallback points at the historical YAML parent rather than its VisDrone child. The generated absolute dataset root avoids that fallback without editing the frozen runner or historical configuration.

Obtain public Ultralytics `yolo11n.pt` in the project root before using the offline trainer. Installed downloader source selects `ultralytics/assets` release `v8.4.0`. During explicit setup:

```sh
.venv/bin/python -c "from ultralytics.utils.downloads import attempt_download_asset; print(attempt_download_asset('yolo11n.pt', release='v8.4.0'))"
```

The required pretrained SHA-256 is `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`, also recorded in the setup receipt. Verify the retrieved bytes; a different asset is a different starting point. This is a download instruction for fresh setup, not a download performed during the recorded training or final assessment.

Use fresh output directories, future deadlines and sequential bounded runs for the two resolution recipes. Both completed historical runs used effective validation max_det 902 after the library automatically raised the requested 300. See the [protocol correction](../reports/metric-protocol-correction-2026-10-15.md).

## Historical final scorer and cached recovery

`score_final.py` is bound to the historical candidate and training receipt. Newly trained checkpoint bytes can differ even with the same recipe, so this is not a generic final-scoring command for newly trained models. Its durable claim is now used. Do not remove it or repeat model inference to conceal the original export failure.

The one final pass processed all 1,610 images. Its partial receipt, source snapshot and prediction cache remain intact. [Final report](../reports/final-test-dev-2026-10-15.md) distinguishes rounded logged metrics, approximate actual-cap 461 reconstruction, and approximate predeclared-cap 300 reconstruction. Exported coordinates/confidences cannot recover every original in-memory digit. Current evaluator source repairs scalar export and reasserts the cap after initialization; it was not rerun on test-dev.

## Verification and readiness

Actual full training, checkpoint/CSV provenance, cached validation matching, isolated final CLI/export/cap guards, and known-box cached AP checks have retained receipts. Final verification binds checkpoint, executed source, freeze, claim, predictions and both reconstruction protocols. Representative validation overlays and the final confusion figure were visually inspected. New remote installation/full training remains unverified.

The README, controlled experiment cycle, validation errors, final report and reproduction instructions are prepared for review. GitHub publication and Canvas submission are unperformed human steps. Any further experiment remains exploratory development work; final test-dev has been exposed and must not guide retuning or be described as a fresh unseen assessment again.

## Portable loss-curve reconstruction — October 17

The original `plot_learning_curves.py` remains historical and writes fixed paths. Use the separate CLI for the retained compact receipt or a new pair of training CSVs:

```sh
.venv/bin/python -B plot_retained_learning_curves.py --history-receipt reports/loss-history-20261015-receipt.json --output outputs/loss-curves-NEW
.venv/bin/python -B plot_retained_learning_curves.py --csv640 outputs/reproduction-640/train/results.csv --csv320 outputs/reproduction-320/train/results.csv --output outputs/new-fit-loss-curves-NEW
```

Each invocation requires a fresh output directory. Both histories must contain all ordered epochs 1–20 and finite losses. It saves PNG/SVG figures, complete retained rows and input/figure hashes without loading models. [Relocated E2E](../reports/portable-loss-plot-e2e-20261017.json) verifies both input forms, exact row preservation and refusal cases. The current result page uses a shareable figure under `reports/figures`; the original output image and historical plotting receipt are preserved.
