# Bounded overnight local training

Run one training job at a time, using the existing project environment:

```sh
.venv/bin/python -B run_bounded.py --config configs/baseline.yaml --output outputs/overnight-640-20261014 --deadline 2026-10-15T08:45:00-07:00 --seconds 28800
```

Use a fresh output name and `configs/resolution320.yaml` for the matched comparison. Deadline timestamp: `1792079100`. The deadline and duration are upper bounds; the earlier one wins. The supervisor samples process-tree RSS every second and terminates the entire process group at 3,000,000,000 bytes. A two-second termination grace may extend the wall deadline slightly. Sampling cannot prevent a transient memory spike.

The runner uses the existing local `yolo11n.pt`, rejects dataset download hooks and missing local split paths, disables automatic package installation, and rejects Python socket connections in the training worker. It writes a dedicated train/validation dataset YAML without a test split. It never invokes test-dev evaluation. The local pretrained checkpoint SHA256 must match `reports/setup-receipt.json` and the receipt explicitly records `test_dev_scored: false`. Moved dataset YAML roots are rebased to their adjacent prepared data directory when the old path is absent. Original configs are unchanged. Numerical library thread environment variables are two, and the training callback resets PyTorch to two after Ultralytics device selection. One trainer subprocess runs; configured one data worker is reduced to zero by installed Ultralytics on CPU.

Sixty seconds before the bound, SIGUSR1 requests a stop at the next batch callback. Installed Ultralytics 8.4.163 breaks the batch loop on `trainer.stop`, then attempts validation and checkpoint saving. Validation may take longer than the grace period; the supervisor still enforces the hard bound. An incomplete first epoch may leave no checkpoint. Later forced stops retain the preceding saved epoch. An interrupted epoch that finishes validation can write a partial-epoch checkpoint, explicitly recorded as partial in `worker-state.json` and `receipt.json`; it must not be reported as a completed epoch.

The runner skips Ultralytics' redundant final validation and optimizer stripping. Every normal epoch still performs configured validation and writes `train/weights/last.pt` and validation-selected `best.pt`. The optimizer/scaler remain in these checkpoints. They are epoch-level recovery evidence, not a promise of exact stochastic resume: model state comes from EMA, and data ordering, augmentation RNG, and partial-epoch position are not fully restored. This runner starts fresh and has no resume option.

Evidence includes `training.log`, `resolved-config.json`, `data.yaml`, `worker-state.json`, and `receipt.json`, with source/config/runner/checkpoint hashes, package versions, completed epochs, partial state, exit status, and sampled peak RSS. `status: incomplete` is a bounded attempt, not a completed experiment. Original full configs still request 20 epochs. The reduced dataset QA run does not contribute experimental accuracy evidence.

## Verification

Safety CLI acceptance (no training):

```sh
.venv/bin/python -B tests/e2e_bounded.py
```

Real tiny local training, only when no other trainer is running:

```sh
.venv/bin/python -B tests/e2e_bounded.py --train
```

The real test uses existing `data/smoke/data.yaml`, writes unique `outputs/bounded-qa-*` config/output evidence, and asserts a full one-epoch completion, two training threads, and hashed best/last checkpoints. It leaves the receipt and log as repeatable artifacts. It does not prove a full dataset run will fit the overnight window.

Verified tiny run: `outputs/bounded-qa-20261014-193033/receipt.json`: completed one epoch / four batches, two numerical training threads, sampled peak tree RSS 647,577,600 bytes; best/last checkpoint epoch 0 and nonempty optimizer state verified. Test-dev was not scored.
