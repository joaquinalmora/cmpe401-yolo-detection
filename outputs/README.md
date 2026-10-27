# Experiment outputs

The setup check is in `smoke/` with its 15-minute-bounded run log at `smoke-run.log`. It contains one-epoch metrics, a checkpoint, and `smoke-result.json`. This is not a full baseline. Earlier failed-check logs are retained separately; the direct Desktop attempt stalled before training, and a scratch attempt exposed zero optimizer steps with Ultralytics' default nominal batch size. Generated contents are ignored by Git; a compact, tracked provenance and result copy is in `reports/setup-receipt.json`.

The separate 128-image CPU timing pilot is in `throughput-640/` with `throughput-run.log`. It is also not a full baseline. Its tracked receipt and interpretation are in `reports/throughput-receipt.json` and `reports/throughput.md`.
