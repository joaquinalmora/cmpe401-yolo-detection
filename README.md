# CMPE 401 — YOLO detection

Small-object drone detection (VisDrone) with YOLO11, taken from laptop training through on-device deployment.

## At a glance

- **New final candidate: 0.216 test-dev mAP50–95, 1.76× the October final (0.122).** YOLO11s trained at 960 pixels on a free Kaggle GPU was chosen on validation (0.283) from four candidates, then scored once on test-dev. It runs at 23 ms per image on the Neural Engine, about 43 fps. [Final candidate](reports/final-candidate-20261124/summary.md)
- **YOLO version comparison (Part V):** YOLOv8s, YOLO11s and YOLO26s trained with the same settings scored within 0.005 validation mAP50–95 of each other, and all run at about 10 ms on the Neural Engine. [Comparison table](reports/versions-20261123/summary.md)
- **49% more accurate at the same on-device speed.** A YOLO11s retrained for 100 epochs on a free Kaggle GPU reached 0.221 validation mAP50–95, against 0.149 for the course baseline. On the Neural Engine it runs at 10.5 ms per image, the same as the smaller baseline. [GPU retraining result](reports/gpu-retrain-20261121/summary.md)
- **4.4× faster on the Apple Neural Engine.** The same weights exported to Core ML FP16 run at 10.1 ms per image instead of 44.1 ms in PyTorch, keeping 99.1% of validation mAP50–95. The ONNX export matches PyTorch to 0.0009 px.
- **A native Mac video player** draws detections at presentation time and measures dropped frames and draw delay. At 12 fps, the 640 model met the frame deadline on 116 of 120 frames.
- **Streaming evaluation.** Projecting boxes forward along each object's motion turned zero matched moving vehicles into 730 under one second of lag. On real drone trajectories it cut median error from 3.6 m to 0.4 m. Its failure on cars braking to a stop is documented.
- **Controlled experiments:** input resolution (640 vs 320: 0.149 vs 0.057 validation mAP50–95), a 40-epoch horizon study, tiling and adaptive resolution. The single test-dev assessment is closed.

For continuation and execution boundaries, start with [the course handoff](../HANDOFF.md). [The checklist](docs/submission-checklist.md) tracks deliverables.

## Native video demo

[![Held versus projected detections on an advancing video frame](reports/streaming-native/poster.png)](reports/streaming-native/plus-one-second/comparison.mp4)

The native Mac comparison shows how far a vehicle moves between inference and display. Both panes follow the video clock. One holds the last available detection, and the other projects it forward from earlier boxes. On a generated traffic scene under measured Core ML draw delays, road localization rose from 0.815 to 0.843 over 934 eligible instances. Adding a deliberate second of lag made the difference visible: held boxes matched zero moving vehicles, projected boxes matched 730. [Measured-delay movie](reports/streaming-native/measured/comparison.mp4) · [Stress-test movie, native launch and verification](reports/streaming-native/README.md)

A separate control used real drone-derived vehicle trajectories with known identities. At a one-second delay, median center error on the primary tracks fell from 3.617 to 0.437 m. But projection overshot cars slowing to a stop in the supplemental sample, raising median error from 0.145 to 0.219 m. [Real-motion evaluation and limits](reports/streaming-native/README.md#does-the-motion-assumption-hold-on-real-driving)

[Run the native Mac player](docs/native-video-demo.md) with generated fixture video or the frozen 640 Core ML export. It overlays source-aligned detections and records startup, processing rate, dropped frames and per-frame draw age. The generated fixture supplies known synthetic predictions and a reproducible canvas capture. The timing definitions and current verification limits are in the guide.

[Watch the ten-second prediction replay](reports/native-video-20261117/traffic-prediction-replay.mp4). It replays actual recorded 640 Core ML predictions over a generated traffic scene. Frames skipped during processing have no overlay. The replay is an offline presentation artifact.

[![Recorded predictions over generated traffic](reports/native-video-20261117/traffic-replay-poster.png)](reports/native-video-20261117/traffic-prediction-replay.mp4)

**October 27 edge deployment study:** the frozen 640/320 weights were measured unchanged across PyTorch, ONNX Runtime and Core ML on an Apple M4 ([results](reports/edge-deployment-20261027/summary.md), [protocol](docs/edge-deployment-study-20261027.md)).
- ONNX FP32 conversion is faithful: raw outputs agree to 0.0009 px, and it is 19% faster at equal 2-thread CPU.
- Core ML FP16 on the Neural Engine cuts 640 latency from 44.1 to 10.1 ms while keeping 99.1% of validation mAP50-95. That is faster than the 320 model in PyTorch, at 2.6× its accuracy.
- 8-bit palettization halves the Core ML file size (5.4 → 2.9 MB).

A setup gate reproduced the historical validation value exactly. There was no retraining, test-dev or reselection; the course candidate is unchanged. Use `edge_benchmark.py` with `.venv-edge` (`requirements-edge.lock.txt`).

**Completed October 24 horizon study:** both separately frozen forty-epoch trajectories finished. Within the new schedules, validation mAP50–95 rose 0.149914→0.162271 at 640 (+1.2357 percentage points) and 0.059613→0.066259 at 320 (+0.6646 points). Late histories flatten and fluctuate; convergence remains unproven. All four endpoint AP matrices were independently reconstructed exactly from saved predictions. [Results and figures](reports/convergence-study-20261024/summary.md) · [Interpretation, verification and reproduction](reports/convergence-study-20261024/interpretation.md) · [Frozen protocol](docs/convergence-study-20261023.md). These single-seed development results preserve the original final candidate and test-dev closure. No automatic additional fits.

The [portable forty-epoch plotting path](docs/portable-horizon-report.md) now regenerates all AP/loss curves and fixed20/40endpoint arithmetic from a compact80-row retained-history file included with source. It needs Matplotlib, with no ignored run files, data or models. [Relocated process checks and actual reconstruction](reports/portable-horizon-20261027/verification.json) pass; this reproduces recorded logs, not detections or training.

**October 18 adaptive-resolution pilot:** stopped at the frozen oracle ceiling. At most 137 extra 960-pixel passes retain 65.12% of the full-resolution small-object matching gain, below the 70% target. The fixed routing rule was not evaluated; no new detector inference or training occurred. [Result and limitations](reports/adaptive-resolution-20261018/summary.md).


[Phase2 recipes, cached verification and reproduction limits](docs/phase2-reproduction.md).

Phase2 spatial-detail study: [full validation report](reports/spatial-confirm-20261015/summary.md) and [selection pilot](reports/spatial-detail-20261015/summary.md). Fixed 960-pixel inference improves development AP at about twice the latency, with a measured large-object recall and false-positive tradeoff. Final test-dev remains closed. The [cached prefix uncertainty analysis](reports/spatial-cluster-20261015/summary.md) finds small-recall gain+7.59to+9.46points across post-hoc resamples, but large-recall change−3.80to+0.21points leaves the earlier tolerance unresolved. [Independent interpretation](reports/spatial-cluster-20261015/interpretation.md).

YOLO11n detects ten object classes in VisDrone aerial images. The project asks how input resolution affects small-object detection and local CPU cost. Both matched full-data 20-epoch runs and validation diagnostics are complete. **The October final candidate was 640 pixels, best checkpoint epoch 20**, selected solely on validation mAP50–95. Its one-time test-dev model pass and approximate cached recovery are documented, including the export failure and runtime protocol deviation. [October final assessment](reports/final-test-dev-2026-10-15.md). A separately frozen November candidate, YOLO11s at 960 pixels, has its own single test-dev pass: [November final candidate](reports/final-candidate-20261124/summary.md). Local reproduction instructions are prepared for review; publication and submission remain.

| Validation measure | 640 pixels | 320 pixels |
|---|---:|---:|
| Selected epoch / trained epochs | 20 / 20 | 16 / 20 |
| Ultralytics mAP50–95 | 0.14850 | 0.05669 |
| Ultralytics mAP50 | 0.26804 | 0.11296 |
| Small-object recall at confidence 0.25, IoU 0.5 | 23.26% | 6.91% |
| Median single-image CPU latency | 22.33 ms | 8.12 ms |
| Full training wall time | 5 h 58 min 56 s | 1 h 48 min 4 s |

The latency comparison uses a frozen 32-image validation subset and two numerical threads. Standard Ultralytics validation used confidence 0.001; the separate error diagnostics use confidence 0.25. These numbers are not official VisDrone challenge AP. The 640 run was still improving at its last epoch, so convergence is not established. See [results](reports/results.md), the [controlled experiment and improvement cycle](reports/resolution-experiment-cycle-2026-10-15.md), and [validation error examples](reports/validation-analysis-20261015.md).

**Metric protocol correction:** training-time validation resolved max_det to 902 for both models, while the final test-dev pass resolved it to 461 despite the frozen request of 300. Direct-predict validation diagnostics retained 300. See the [runtime-cap erratum](reports/metric-protocol-correction-2026-10-15.md); no repeat test-dev model pass is authorized by this correction.

[Training-versus-validation loss curves](reports/training-dynamics-2026-10-15.md) show all box, classification and DFL components for both runs.

[Additional validation study](reports/resolution-matrix-2026-10-15.md) crosses training and inference resolution using the existing epoch-20 checkpoints. All four cells are complete; the full-precision caches reproduce AP independently.

## Environment and data

Recorded full runs used Python 3.12.15, Ultralytics 8.4.163, PyTorch 2.14.0, Apple M4 CPU, seed 401 and two numerical threads. The local environment is `.venv`; [requirements](requirements.lock.txt) record installed dependencies. A fresh environment can be created with Python 3.12 and `python -m venv .venv`, then `.venv/bin/python -m pip install -r requirements.lock.txt`. Installing packages and obtaining data require network access; measured training/analysis used only local files.

Prepared VisDrone2019-DET splits contain 6,471 train, 548 validation and 1,610 test-dev images. Training and model selection use only train/validation. [Setup provenance](reports/setup-receipt.json) records source URLs, ZIP hashes and conversion details. Original annotations are preserved. [Preparation script](prepare_data.py) and [local dataset config](data/visdrone.yaml) document the layout. Keep the pretrained `yolo11n.pt` matching the setup receipt hash in the project root; the bounded runner refuses a different or missing model. Environments, data and weights stay outside the notes vault.

## Reproduce training and analysis

For a fresh checkout, follow the [setup and artifact review](docs/reproduction-review.md), including pretrained model retrieval and the dataset YAML path.

Run from this project directory. Use a fresh output path, a future timezone-qualified deadline, and an appropriate duration cap. This example starts a new 640-pixel run; it never resumes or overwrites the recorded experiment:

```sh
.venv/bin/python -B prepare_reproduction_config.py --output outputs/reproduction-config
.venv/bin/python -B run_bounded.py --config outputs/reproduction-config/baseline.yaml --output outputs/reproduction-640 --deadline 2026-12-01T08:45:00-08:00 --seconds 28800
```

Replace the example deadline before use. For the matched 320-pixel run, use `outputs/reproduction-config/resolution320.yaml` and another fresh output directory. The generated configuration copies preserve the original recipes and historical dataset YAML. Both configs pin batch 2 / nominal batch 2, AdamW, augmentations and 20 epochs. Run sequentially. The [bounded runner documentation](docs/bounded-training.md) explains deadline, memory, checkpoint and resume limits. An incomplete receipt is not a completed baseline. The original config comments are preserved historical planning context; [receipts](outputs/overnight-640-20261014/receipt.json) establish what actually ran.

Regenerate the validation predictions or rerun matching directly from the frozen cache using [validation analysis commands](docs/validation-analysis.md). For example:

```sh
.venv/bin/python -B analyze_detection.py analyze --cache outputs/validation-analysis-640-20261015/predictions.json --output outputs/validation-analysis-reproduction
.venv/bin/python -B tests/e2e_detection_analysis.py
.venv/bin/python -B tests/e2e_bounded.py
```

The bounded runner test above checks CLI safety without training. Its optional `--train` mode uses the existing tiny smoke subset, not the full dataset. Raw training evidence includes [640 metrics](outputs/overnight-640-20261014/train/results.csv), [320 metrics](outputs/overnight-320-20261014/train/results.csv), logs, resolved configs and hashed best/last weights. Final candidate weights are `outputs/overnight-640-20261014/train/weights/best.pt`; verification is recorded [here](reports/resolution-comparison-20261015-verification.json).

## Submission readiness

[Requirement-by-requirement checklist](docs/submission-checklist.md) maps local evidence and the remaining human steps.

Both instructor-defined projects are required, 30% combined and due December 13: documented repository with source, models or reproduction instructions, results and comprehensive README. No separate paper/video requirement was identified for these two projects. The controlled resolution comparison supplies the required improvement cycle; another long training run is not automatically required.

Full clean-clone retraining is unverified. Large ignored local artifacts are not uploaded assets; source/report files remain uncommitted. Remaining human steps are claims/authorship/file-list review, explicitly authorized publication and course submission. Closed test-dev results must not drive retuning or another final model pass.

October23 [isolated-source reproduction checks](reports/isolated-source-20261023/summary.md) passed for synthetic/CLI/report paths. A fresh stdlib environment was used where sufficient; numerical checks reused installed environments. Subsequent [fresh main-environment verification](reports/fresh-main-environments-20261023/summary.md) passed actual installation, exact package/import checks and selected source acceptance. Full scientific retraining remains unverified.
