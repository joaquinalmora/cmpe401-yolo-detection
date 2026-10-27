# YOLO11n CPU throughput pilot

This is a bounded feasibility measurement, not the assignment baseline. The exact run selection, settings, package versions, hashes, timings, and memory reading are in `throughput-receipt.json`. Raw logs and checkpoint are in `outputs/throughput-640/` and `outputs/throughput-run.log` (ignored by Git).

A deterministic seed-401 sample of 128 distinct train images was fitted for one epoch at 640 pixels, batch 2 and nominal batch 2, on Apple M4 CPU with two training threads. Sixteen validation images were separate from training; test-dev was untouched. Ultralytics performed final saved-checkpoint validation on those 16 images even though the `val` argument was false. The run completed 64 batches and 64 optimizer steps, changed trainable weights, produced finite losses, and saved a checkpoint. The copied checkpoint SHA-256 matches the recorded source artifact. It remained below the 180-second training and 240-second worker limits.

| Measure | Observed |
| --- | ---: |
| First 8 batch median / p90 | 0.330 / 0.357 s |
| Remaining 56 batch median / p90 | 0.344 / 0.365 s |
| All training batches | 22.99 s |
| Complete `model.train()` call | 38.90 s |
| Worker total, including subset copy/model load | 39.16 s |
| Peak process resident memory | 1,101,692,928 bytes (~1.03 GiB) |

At batch 2, a 6,471-image train epoch has 3,236 steps. Multiplying the measured steady median and p90 gives **18.5–19.7 minutes of batch time per 640-pixel epoch** on this machine. The projection is illustrative, from one sampled epoch: it excludes full validation, checkpoint writing, cache/data variability, and changes across epochs. Twenty epochs would mean roughly 6.2–6.6 hours of batch time alone; this is a planning estimate, not a measured full run. The full baseline configuration remains provisional.

The pass ran under `/private/tmp/cmpe401-yolo-throughput` with the course project's `.venv`, pretrained checkpoint, and prepared dataset as read-only sources; only the sampled images and labels were copied into scratch. This avoided sandbox file-read stalls seen during the earlier direct Desktop smoke attempt. Verified outputs were copied back to the course project. Direct Desktop execution of this pilot was not attempted. The recorded 16-image mAP is not evidence of final quality or official VisDrone challenge AP; the evaluation rules are in `docs/evaluation-protocol.md`.
