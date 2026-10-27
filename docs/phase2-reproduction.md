# Phase2 reproduction and review

The [portable weight-free recipe record](../reports/phase2-recipes-20261015.json) records actual checkpoint/cache identities, complete-pipeline controls, match rules, grouping and paired-resampling settings. [Existing fresh setup/reproduction guidance](reproduction-review.md) covers public VisDrone/pretrained assets, conversion, dependencies and the matched20-epoch training recipes.

## Cached-only verification

With the preserved local assets present, run from this repository:

```sh
.venv/bin/python -B report_spatial_confirm.py
.venv/bin/python -B report_spatial_cluster.py --output outputs/spatial-cluster-20261015
```

The first report uses Ultralyticsmetricfunctions to verify savedAP statistics, but does not load a checkpoint or predict. The second uses NumPy and Matplotlib from this project’s locked environment and independently recomputes point totals,10,000 paired prefix draws and all 304leave-one-prefix-out values. No detector runs and no final set opens. Generated summaries may be rewritten; [independent scientific interpretations](../reports/spatial-cluster-20261015/interpretation.md) remain separate.

Production uncertainty source/input/test hashes were frozen before interval computation in `outputs/spatial-cluster-plan-20261015/analysis-freeze.json`. E2Ewrittenbeforeimplementation checks unequalGT/image support, pairedduplicatecluster draws, missingdenominatorcounts without redraw, row-order invariance, seedreproduction, duplicateGT and changed-cache rejection. Scientificstage2.479s/0.913GB, no modelimports/inference; originalpointcounts matched beforeintervals. Astra separately reproduced all76groups/548imagepairs,10000draws and304LOO values.

## Boundaries of reproduction

Each old image contains three recorded pipeline times. The prefixbootstrap resamples intactpairedimagegroups and preserves those times; it does not measure run-to-run timing variation. Prefixes are unverified scene proxies. The same epoch20checkpoint and fixed full640/full960square/batch1/cap902settings apply; historical rectangular/batch2validator metrics are separate. Converted-label diagnostics and cachedAP are not officialVisDronechallenge scores.

Fresh reproduction needs the original trained640checkpoint or a new independent training instance, public data conversion and retained frozenrecipe. Models/data/mostoutputs staylocalandignored, so localartifactlinks do not imply remoteavailability. Historicalphase2launchers include exact input/source hashes and the October16cutoff; a later independent run needs a new identity, reviewedfuture deadline andnew freeze. Do not relaunch the old queue, overwrite oldoutputs, reset caps, tune ontest-dev or repeat its closed model pass. The original partialexportreceipt and approximatecachedrecovery remain intact. No new resolution/tilegrid follows the current result.

## October 16 relocation check

Selected source files were copied into an independent local staging directory. [Verification receipt](../reports/reproduction-relocation-20261016.json) records the checked commands and limits. This used already installed dependencies; it was not a fresh package installation, a complete publication bundle or repeated model training. Existing uncommitted/untracked source files must be included during human repository preparation; a clone of the current committed history alone does not contain all of this work.

Synthetic relocation with a space-containing checkout path verified the new configuration exporter; only dataset pointers changed and historical inputs remained intact. This did not run the detector or independently verify real image contents.

## Shared support and source export

The core project path and historical phase-two layout are distinguished in [the shared reproduction contract](../../SHARED-REPRODUCTION.md). Phase-two launchers require the parent orchestration source and some sibling time-series helpers/environment; the publication candidate includes those common sources. Old ledgers/claims/caches remain excluded, and old launch commands are not generic future-run instructions.

## Completed forty-epoch horizon extension

The [October24 report](../reports/convergence-study-20261024/interpretation.md) documents the separate prospective forty-epoch family, all fixed endpoint metrics, exact raw-prediction reconstruction and a model-free cached-report command. Its raw data/copies, predictions, checkpoints and consumed ledger remain ignored local evidence. Exported reports/figures do not make those assets available in a remote clone. The old execution activation cannot be reused. Fresh main-dependency installation/source acceptance passed; complete retraining is still unverified.
