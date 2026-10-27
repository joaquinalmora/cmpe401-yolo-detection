# Edge deployment study: results, October 27, 2026

**Outcome:** complete. All 17 scheduled steps plus the setup gate finished cleanly within the frozen [protocol](../../docs/edge-deployment-study-20261027.md). No retraining, no test-dev access, and no change to the course candidate. All numbers are Ultralytics validation metrics on converted labels, from a single run on one Apple M4 laptop (macOS 27.0.1).

![Latency versus relative accuracy](pareto.png)

## Main results

| Input | Deployment | Resource class | mAP50-95 (% of PyTorch) | Median latency | Inference only | Model size |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 640 | PyTorch FP32, 2 threads (reference) | 2-thread CPU | 0.14825 (100%) | 44.1 ms | 40.0 ms | — |
| 640 | ONNX Runtime FP32, 2 threads | 2-thread CPU | 0.14825 (100.0%) | 35.6 ms | 30.0 ms | 10.6 MB |
| 640 | Core ML FP16, CPU only | Core ML-managed CPU | 0.14779 (99.7%) | 19.7 ms | 16.1 ms | 5.4 MB |
| 640 | Core ML FP16, CPU + Neural Engine | accelerator-assisted | 0.14694 (99.1%) | 10.1 ms | 6.5 ms | 5.4 MB |
| 640 | Core ML 8-bit palettized, CPU + Neural Engine | accelerator-assisted | 0.14678 (99.0%) | 9.6 ms | 6.2 ms | 2.9 MB |
| 320 | PyTorch FP32, 2 threads (reference) | 2-thread CPU | 0.05650 (100%) | 13.6 ms | 10.8 ms | — |
| 320 | Core ML FP16, CPU + Neural Engine | accelerator-assisted | 0.05641 (99.8%) | 5.5 ms | 2.4 ms | 5.4 MB |

All 12 rows, including p90, load/compile time, memory and raw-output agreement: [results table](results-table.md).

**What the evidence supports:**

- **ONNX conversion is faithful.** It meets every pre-declared threshold. Raw pre-NMS outputs on 8 images differ by at most 0.0009 px (p99 box) and 6e-6 (class score), and mAP differs by under 1e-5. At equal 2-thread CPU resources it is 19% (640) and 35% (320) faster end to end than PyTorch.
- **Core ML on the Neural Engine is the fastest option measured.** At 640 it cuts end-to-end latency 4.4× (44.1 → 10.1 ms; inference alone 40.0 → 6.5 ms) and keeps 99.1% of mAP50-95. The compute plan places 242 operations on the Neural Engine. This is accelerator-assisted, not an equal-resource comparison with the 2-thread CPU rows.
- **The 640 model on the Neural Engine is faster than the 320 model in PyTorch** (10.1 vs 13.6 ms), with 2.6× the mAP50-95 (0.147 vs 0.057). On this machine, the deployment format matters as much as the input-size trade-off studied in the original course cycle.
- **8-bit palettization mainly saves space.** It roughly halves the Core ML file (5.4 → 2.9 MB) for about 5% lower latency and a further 0.1–0.9 percentage points of relative mAP.
- **Reduced precision perturbs low-confidence anchors far more than kept detections.** On anchors the reference scores at 0.25 or above (1,550 at 640), the maximum box difference is 0.65–1.05 px. Across all anchors it reaches 72–164 px, but NMS discards those anchors.

## Checks and disclosures

- **Setup gate:** T32 at 640 with historical direct-validation settings reproduced **0.1485071010368237** exactly, within the 1e-6 tolerance. The export environment's NumPy 2.3.5 pin (needed by coremltools) therefore did not change PyTorch accuracy.
- **Settings effect:** the matrix's square batch-1 validation gives 0.148255, versus 0.148507 for historical rect validation. The −0.00025 comes from validation settings, not conversion. At 320, the historical-settings diagnostic gives 0.056684, consistent with the recorded epoch-16 training-time 0.05669 (no gate).
- **Historical latency not reproduced:** the rect-shaped T32 latency now measures 27.2 ms (640) and 10.0 ms (320), versus 22.33 and 8.12 ms recorded on October 15. The Python environment and OS build differ; the cause is not established. All comparisons here use the same session.
- **Drift:** repeat T32 latency was 44.11 → 43.83 ms at 640 and 13.56 → 14.26 ms (+5%) at 320. The 320 order was reversed as planned.
- **Load time:** exported models construct lazily, so their first predict includes loading and compilation: about 0.7–0.8 s for Neural Engine rows, versus about 0.16 s on CPU.
- **Memory:** sampled peak process-tree RSS was 0.50–0.66 GB in every row. RSS may miss unified memory used by the Neural Engine.
- **Overlap:** a ~6 s reporter QA job ran at about 23:00:50 UTC, during step 01's validation phase (640 T32). Accuracy is unaffected; no latency phase overlapped.
- **Execution:** single-use activation at 22:59:47 UTC; the 1,024.6 s run fit well inside the 3 h cap. All 55 recorded process identities ended. Checkpoint hashes were unchanged before and after, and the test-dev claim file is untouched.

## Verification and reproduction

- Runner process E2E: 4/4 groups on public `yolo11n.pt` and synthetic images ([receipt](runner-QA.json)). It covers export from a copy, forced backend settings, timeouts, memory and gross caps, the failed-gate path, single-use activation and change refusal.
- Reporter E2E: 3/3 groups ([receipt](reporter-QA.json)).
- Hashes of plan, sources, lock and checkpoints: [sha256.txt](sha256.txt). Frozen configuration: [config.json](config.json). Raw results with all 96 timings per row: [results.json](results.json).

```sh
python3.12 -m venv .venv-edge && .venv-edge/bin/pip install -r requirements-edge.lock.txt
.venv-edge/bin/python -B edge_benchmark.py plan --config configs/edge-deployment-20261027.json --output outputs/edge-plan-NEW
.venv-edge/bin/python -B edge_benchmark.py run --plan outputs/edge-plan-NEW --output outputs/edge-run-NEW --deadline <ISO time with offset>
.venv-edge/bin/python -B report_edge_deployment.py --results outputs/edge-run-NEW/results.json --output outputs/edge-report-NEW
```

**Limits:** one machine and one run, so no confidence intervals or cross-device claims. Converted labels, not official VisDrone AP. Neural Engine rows are not equal-resource with CPU rows. The study selects no deployment and does not change the frozen course candidate.
