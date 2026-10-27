# CPU throughput pilot acceptance and failure modes

This acceptance was set before writing or running the pilot. The pilot estimates feasibility only; it is not a baseline or a model-quality comparison.

## Failure modes to guard against

- Source images or labels could come from validation or test-dev, or a repeated file could bias timing. Select 128 unique train images with a recorded seed and 16 validation images separately; record IDs and a selection hash.
- A tiny epoch can finish with zero optimizer updates when Ultralytics accumulates its default nominal batch of 64. Set both batch and nominal batch to 2, count actual optimizer calls, and confirm model parameters change.
- First-step setup and data loading can distort a full-epoch projection. Record every batch duration, show first-eight versus later durations, and keep model setup/validation separate from per-batch time.
- The larger input might run out of memory or exceed a sensible local budget. Limit model training to 180 seconds, the entire worker to 240 seconds, use CPU with two training threads and batch 2, and keep outputs under a separate run name.
- A valid checkpoint or metric row alone does not prove useful training. Require finite training losses, 128 train images, at least 64 completed batches and optimizer steps, and a changed trainable parameter.
- An Ultralytics validation number can be mistaken for the official VisDrone AP because ignored-region treatment differs. This pilot does not score test-dev or claim benchmark accuracy.
- The sandbox may stall when executing the Python environment from Desktop with escalated filesystem access. Run the same project environment and checkpoint from writable scratch, copy only selected inputs there, and copy verified outputs back without overwriting existing runs.

## Pass condition and artifact

A passing `reports/throughput-receipt.json` records the exact selected IDs, source/checkpoint hashes, package versions, batch and optimizer counts, batch time distribution, training interval, total worker time, peak resident memory, estimated full train epoch range with assumptions, and copied artifact checksum. Preserve the raw run log and Ultralytics settings under `outputs/throughput-640/`. Stop and report if the 180/240-second bounds are hit.
