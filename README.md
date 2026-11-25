# CMPE 401: YOLO detection

Small-object drone detection on VisDrone with YOLO11, from laptop training through on-device deployment. CMPE 401 instructor-defined project 1. [Checklist against the brief](docs/submission-checklist.md)

## At a glance

- **Final candidate: 0.216 test-dev mAP50–95, 1.76× the October final (0.122).** YOLO11s trained at 960 pixels on a free Kaggle GPU was chosen on validation (0.283) from four candidates, then scored once on test-dev. It runs at 23 ms per image on the Neural Engine, about 43 fps. [Final candidate](reports/final-candidate-20261124/summary.md)
- **Version comparison (Part V).** YOLOv8s, YOLO11s and YOLO26s trained with the same settings scored within 0.005 validation mAP50–95 of each other, and all run at about 10 ms on the Neural Engine. [Comparison table](reports/versions-20261123/summary.md)
- **49% more accurate at the same on-device speed.** YOLO11s retrained for 100 epochs reached 0.221 validation mAP50–95 against 0.149 for the course baseline, at 10.5 ms per image on the Neural Engine. [GPU retraining](reports/gpu-retrain-20261121/summary.md)
- **4.4× faster on the Apple Neural Engine.** Core ML FP16 runs the baseline at 10.1 ms instead of 44.1 ms in PyTorch, keeping 99.1% of validation mAP50–95. [Edge study](reports/edge-deployment-20261027/summary.md)
- **Native Mac video player and streaming evaluation.** Projecting boxes along each object's motion turned zero matched moving vehicles into 730 under one second of lag; on real drone trajectories it cut median error from 3.6 m to 0.4 m, and it fails on cars braking to a stop. [Streaming results](reports/streaming-native/README.md)

## Course results

The baseline is YOLO11n trained for 20 epochs on a laptop CPU, compared at two input resolutions with the same seed, data and schedule ([controlled experiment and improvement cycle](reports/resolution-experiment-cycle-2026-10-15.md)):

| Validation measure | 640 pixels | 320 pixels |
|---|---:|---:|
| Selected epoch / trained epochs | 20 / 20 | 16 / 20 |
| Ultralytics mAP50–95 | 0.14850 | 0.05669 |
| Ultralytics mAP50 | 0.26804 | 0.11296 |
| Small-object recall at confidence 0.25, IoU 0.5 | 23.26% | 6.91% |
| Median single-image CPU latency | 22.33 ms | 8.12 ms |
| Full training wall time | 5 h 59 min | 1 h 48 min |

Higher resolution roughly tripled small-object recall at nearly three times the latency. The [loss curves](reports/training-dynamics-2026-10-15.md) show the 640 run still improving at its last epoch, so convergence was not established; the [40-epoch horizon study](reports/convergence-study-20261024/summary.md) raised it to 0.162 with late flattening. [Error analysis on all 548 validation images](reports/validation-analysis-20261015.md) breaks results down by object size and class.

**Test-dev, scored once per frozen candidate.** The October YOLO11n at 640 scored 0.122 mAP50–95 ([assessment](reports/final-test-dev-2026-10-15.md), including its export failure and [detection-cap erratum](reports/metric-protocol-correction-2026-10-15.md)). The November YOLO11s at 960 scored 0.216 ([final candidate](reports/final-candidate-20261124/summary.md)). These are Ultralytics metrics, not official VisDrone challenge scores.

## Further studies

| Study | Result | Report |
| --- | --- | --- |
| Training × inference resolution | All four combinations; full-precision caches reproduce AP independently | [Matrix](reports/resolution-matrix-2026-10-15.md) |
| 960-pixel inference on the 640 model | Better small-object AP at about twice the latency, with a large-object trade-off | [Spatial study](reports/spatial-confirm-20261015/summary.md), [uncertainty](reports/spatial-cluster-20261015/summary.md) |
| Adaptive resolution | Stopped: at most 65% of the full-resolution gain against a 70% target | [Pilot](reports/adaptive-resolution-20261018/summary.md) |
| Edge deployment | ONNX matches PyTorch to 0.0009 px; Core ML 4.4× faster; 8-bit palettization halves the file | [Edge study](reports/edge-deployment-20261027/summary.md) |
| GPU retraining and versions | YOLO11s, YOLOv8s and YOLO26s on a free Kaggle T4 | [Retraining](reports/gpu-retrain-20261121/summary.md), [versions](reports/versions-20261123/summary.md) |

## Native video demo

[![Held versus projected detections on an advancing video frame](reports/streaming-native/poster.png)](reports/streaming-native/plus-one-second/comparison.mp4)

The native Mac player overlays detections at presentation time and records startup, processing rate, dropped frames and draw delay. This comparison shows how far a vehicle moves between inference and display: one pane holds the last detection, the other projects it forward from earlier boxes. [Measured-delay movie](reports/streaming-native/measured/comparison.mp4) · [Run the player](docs/native-video-demo.md) · [Prediction replay](reports/native-video-20261117/traffic-prediction-replay.mp4)

## Environment and data

Recorded runs used Python 3.12, Ultralytics 8.4.163, PyTorch 2.14.0, an Apple M4 CPU, seed 401 and two numerical threads. Create the environment with `python3.12 -m venv .venv` and `.venv/bin/python -m pip install -r requirements.lock.txt`. Core ML work uses `.venv-edge` ([lock](requirements-edge.lock.txt)).

VisDrone2019-DET has 6,471 train, 548 validation and 1,610 test-dev images; training and selection use only train and validation. [Preparation script](prepare_data.py), [dataset config](data/visdrone.yaml) and [setup provenance](reports/setup-receipt.json) record sources, hashes and conversion. The pretrained `yolo11n.pt` must match the setup receipt's hash.

## Reproduce

Follow the [setup and artifact review](docs/reproduction-review.md) for a fresh checkout. Use a fresh output path and a future deadline; this never resumes or overwrites a recorded run:

```sh
.venv/bin/python -B prepare_reproduction_config.py --output outputs/reproduction-config
.venv/bin/python -B run_bounded.py --config outputs/reproduction-config/baseline.yaml --output outputs/reproduction-640 --deadline 2026-12-01T08:45:00-08:00 --seconds 28800
```

Use `resolution320.yaml` for the matched 320-pixel run. The [bounded runner guide](docs/bounded-training.md) explains the deadline, memory and resume limits. The Kaggle GPU runs are rebuilt with `kaggle/build.py` ([protocol](docs/gpu-retrain-20261121.md)).

Re-run validation analysis from the frozen cache ([commands](docs/validation-analysis.md)):

```sh
.venv/bin/python -B analyze_detection.py analyze --cache outputs/validation-analysis-640-20261015/predictions.json --output outputs/validation-analysis-reproduction
.venv/bin/python -B tests/e2e_detection_analysis.py
.venv/bin/python -B tests/e2e_bounded.py
```

Fresh installation and selected source checks passed ([verification](reports/fresh-main-environments-20261023/summary.md)); full retraining from a clean clone has not been verified. Weights, data and outputs stay out of Git and are reproducible from these instructions.
