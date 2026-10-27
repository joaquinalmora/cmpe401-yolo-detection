# Edge deployment study: protocol, October 27, 2026

Status: **revised after independent review (approve with changes); not yet executed.** The user asked for this new engineering study on October 27 and reported the laptop free that day. It does not reopen the completed experimental cycle, retrain anything, touch test-dev or reselect the course candidate. Execution additionally requires the runner's process E2E to pass first. The activation is then single-use.

## Question

For the frozen course candidate (YOLO11n, 640 px, epoch 20) and the 320 px comparison model, how do **validation accuracy, single-image latency, model load time, memory and file size** change when the same weights are deployed through ONNX Runtime and Core ML at reduced precision on this laptop (Apple M4, macOS 27.0.1)?

Deliverables: a measured accuracy/latency/memory table and Pareto figure, and a verified, repeatable export-and-benchmark tool. Non-goals: a higher mAP, a recommended deployment, a new final candidate, official VisDrone metrics, or cross-device claims.

## Fixed inputs

| Item | Identity |
| --- | --- |
| 640 candidate | `outputs/overnight-640-20261014/train/weights/best.pt`, SHA256 `e597b7bb0ffb5f112b4fd5a1fcaeb21ccc8bc3496f6519dcd8ca23af465a38d1` |
| 320 model | `outputs/overnight-320-20261014/train/weights/best.pt` (epoch 16), SHA256 `a9d595d8981d288300eaddc8067f0152d2d47e8b2945a070eeb31509bb2bf9c6` |
| Validation | `data/visdrone.yaml` val split: 548 images with converted labels (ignored regions and "others" dropped). Ultralytics validation metrics, not official VisDrone AP. A derived YAML lists only train and val; there is no test key. |
| Closed | test-dev, already used once (`outputs/final-test-dev.claim`). Training images are never read. |

Checkpoints are copied before export, so artifacts never land beside the originals. The originals are re-hashed before and after the run.

## Environment

`.venv-edge` holds the main lock's exact pins plus `onnx==1.23.2`, `onnxruntime==1.31.1`, `onnxslim==0.1.98`, `coremltools==9.0` and `scikit-learn==1.9.1` (needed for Core ML palettization). It runs Python 3.12.16 and was installed October 27; `pip check` is clean. The full freeze is retained as `requirements-edge.lock.txt`; the main `.venv` is untouched. The run sets `YOLO_AUTOINSTALL=false` and `YOLO_OFFLINE=true`.

**Known deviation:** Ultralytics' Core ML backend requests `numpy<=2.3.5`, while the lock pins NumPy 2.5.3. The check only warns and continues. Core ML behaviour under this combination is established by the E2E, not assumed.

## Configurations (6 per resolution, 12 total)

Each model is exported at a fixed square input, batch 1, no NMS inside the model, and the opset recorded. Ultralytics post-processing applies the same NMS to every row.

| ID | Backend | Weights / compute | Execution | Resource class |
| --- | --- | --- | --- | --- |
| T32 | PyTorch (reference) | FP32 | CPU, 2 threads | 2-thread CPU |
| T32-mt | PyTorch | FP32 | CPU, default threads | unrestricted CPU |
| O32 | ONNX Runtime | FP32 | `CPUExecutionProvider` only, intra-op 2 threads, default graph optimization (recorded) | 2-thread CPU |
| C16-cpu | Core ML ML Program | FP16 weights (FP16 compute not separately proven) | `CPU_ONLY` | Core ML-managed CPU threads |
| C16-ne | Core ML ML Program | FP16 weights | `CPU_AND_NE` | accelerator-assisted |
| C8-ne | Core ML ML Program | 8-bit k-means weight palettization (weight threshold 512), FP16 activations | `CPU_AND_NE` | accelerator-assisted |

`CPU_AND_NE` is Ultralytics' own Core ML default. Its source records that `ALL` and `CPU_AND_GPU` abort through an MPSGraph compiler bug with coremltools 9.x. Only the 2-thread CPU rows are equal-resource comparisons. The table labels every row's resource class, and Neural Engine use is claimed only where the Core ML compute plan shows it.

## Measurements

**Setup check (gate).** Run T32 at 640 with the historical direct-validation settings: `rect` default (True), batch 2, conf 0.001, IoU 0.7, `device=cpu`, `workers=0`, imgsz 640, 2 threads, and max_det forced to 902 by the same `on_val_batch_start` callback. It must reproduce **0.1485071010368237** mAP50-95 (`outputs/resolution-matrix-full-20261015/train640-infer640/metrics.json`; byte-identical weights) within 1e-6. On failure, stop before the matrix. At 320 the same historical-settings run is a **diagnostic only**: the only direct anchor validated a different checkpoint (epoch 20), and the epoch-16 training-time value 0.05669 is reported alongside without a gate.

**Accuracy.** All 12 rows use Ultralytics validation on all 548 images with identical settings: batch 1, `rect=False`, conf 0.001, IoU 0.7, max_det 902 (resolved value recorded). Report mAP50-95, mAP50 and the difference from T32 at the same resolution. Show T32's historical-settings result next to its `rect=False` result, so the settings effect is not mistaken for a conversion effect.

**Raw-output agreement.** On the first 8 sorted validation images, letterboxed to the same square tensor, compare each exported backend's raw pre-NMS output with T32's: maximum absolute difference of box coordinates (pixels) and class scores. **O32 counts as faithful** if box difference ≤ 0.05 px, score difference ≤ 1e-4 and |ΔmAP50-95| ≤ 5e-4. Otherwise it is labelled "not faithful" and still reported. Reduced-precision rows are reported as measured, with no threshold.

**Latency.** The first 32 sorted validation images, one at a time from file path through `predict` (decode, preprocess, inference, NMS), with `rect=False` for every backend so all receive the same square input; conf 0.25, IoU 0.7, max_det 300. One setup call plus 3 warmups, then 3 timed passes (96 timings, all retained). Report median, mean, p90 and p99 of end-to-end `perf_counter` time, and the median of Ultralytics' inference-only time. A separate T32 `rect=True` latency at each resolution connects to the historical 22.33/8.12 ms, which were rect-shaped.

**Load time.** Cold model construction, the first `predict` (which includes Core ML compilation), and warm medians, all reported separately.

**Order and drift.** At 640: T32, T32-mt, O32, C16-cpu, C16-ne, C8-ne, then a repeat T32 latency-only drift check. At 320 the order is reversed, again followed by a T32 drift check. Each configuration runs in a fresh process after a 30 s idle cool-down. Background load and thermal state are otherwise uncontrolled, which is disclosed.

**Backend evidence.**
- ONNX Runtime: session providers, intra-op thread count, graph optimization level and runtime version.
- Core ML: the compute unit actually applied, and the compute plan's per-operation preferred-device counts (recorded as unavailable, with the error, if the API fails).
- PyTorch: thread count after the setup call.
- All rows: versions of coremltools, ONNX Runtime, onnx, onnxslim, macOS and Python, plus every exported artifact's SHA256 and size.

**Memory.** Peak process-tree RSS sampled every 0.2 s, tagged by phase (export, validation, latency). RSS may not capture unified memory used by the GPU or Neural Engine, and short phases get few samples; this is disclosed.

## Execution limits

One activation, a fresh output directory and an owned process tree under a 3 GB sampled RSS cap. Per-configuration cap 20 min; gross cap 3 h; an explicit deadline. Any failure (export, conversion, validation, cap) is recorded as that row's result, and the remaining rows proceed. There are no retries with altered settings and no substitute formats. Adding a format afterwards requires a new reviewed protocol. Before execution, the runner's process E2E must pass on the public pretrained `yolo11n.pt` with generated images.

## Reporting rules

Report all rows, including failures and "not faithful" labels, with each row's resource class. Present the Pareto figure without a "recommended" annotation. This is a single run on one machine: no confidence intervals or cross-device claims. The course candidate and its frozen numbers stay unchanged, and nothing here selects a model.
