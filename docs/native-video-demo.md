# Native Mac video playback

The native player opens a local video, draws the ten VisDrone classes over each processed frame, and saves a fresh timing receipt plus a canvas PNG. It uses AppKit, Core ML and the installed ffmpeg decoder. The player accepts the frozen checkpoint exported at 640 or 960 pixels and validates the raw output geometry. Choose a clip with clear usage rights and an upright encoded image.

[Watch the recorded prediction replay](../reports/native-video-20261117/traffic-prediction-replay.mp4) without setup. The scene is generated, and the boxes are actual recorded 640 Core ML predictions. This offline replay leaves skipped frames without overlays. [Replay construction receipt](../reports/native-video-20261117/traffic-replay-receipt.json).

## Try the generated fixture

From the repository root, use macOS with the Swift command-line tools, ffmpeg/ffprobe and the existing Python environment containing psutil. No model is required for this fixture.

```sh
mkdir -p outputs/native-fixture-media
ffmpeg -v error -f lavfi -i 'color=black:s=320x180:r=12:d=3' \
  -c:v libx264 -pix_fmt yuv420p outputs/native-fixture-media/fixture.mp4
.venv/bin/python -B native_video.py \
  --video outputs/native-fixture-media/fixture.mp4 --fixture \
  --output outputs/native-fixture-NEW --seconds 4 --fps 12 \
  --deadline "$(date -v+5M '+%Y-%m-%dT%H:%M:%S%z')"
```

The fixture supplies known synthetic car and van predictions on generated media. Its duplicate car prediction is removed by class-aware NMS. The two retained boxes overlap intentionally. The title and caption identify synthetic predictions. `--confidence 0.8` retains only the fixture car. The default confidence is 0.25, NMS IoU 0.7 and maximum 300 detections.

The launcher compiles Swift into the fresh output directory, records input/source hashes and a consumed activation, and samples the owned process tree every 0.1 seconds. It caps gross time at 180 seconds, sampled RSS at 3 GB, numerical threads at two and source duration at 120 seconds. The sleep guard follows the owned process. The two-thread fields refer to numerical-library environment controls. Core ML manages its own worker threading and compute placement. Sampled process RSS can omit accelerator allocations. An existing output directory is refused. Use a fresh name on each invocation.

## Reproduce the generated traffic scene

The included generator draws a ten-second, 960×540 traffic scene at 12 fps from shapes, with a fixed seed and no external media. Run it with Pillow and ffmpeg, then use the resulting local video as the input to the Core ML command below.

```sh
.venv/bin/python -B native/generate_traffic.py --output outputs/traffic-source-NEW
```

The November 17 input SHA-256 was `466b1ba9ddb5a1661c0b91da0f4ee1be17893f6c660c3d033dfc362423958978`. Different encoder versions can produce different file bytes. [Original scene generator](../native/generate_traffic.py)

## Use the frozen Core ML export

The existing local export is under `outputs/edge-deployment-run-20261027/05-640-C16-ne-full/model.mlpackage`. That ignored artifact is required locally. It is derived from the unchanged epoch-20 course checkpoint. Use it in place of `--fixture`.

```sh
.venv/bin/python -B native_video.py \
  --video /absolute/path/to/permitted-clip.mp4 \
  --model outputs/edge-deployment-run-20261027/05-640-C16-ne-full/model.mlpackage \
  --output outputs/native-model-NEW --seconds 30 --fps 30 \
  --deadline "$(date -v+5M '+%Y-%m-%dT%H:%M:%S%z')"
```

The launcher compiles the model into its own output directory with `xcrun coremlcompiler`, then loads the `.mlmodelc` using CPU and Neural Engine compute units. A precompiled `.mlmodelc` can also be supplied. Backend placement remains Core ML's choice.

The adapter expects an RGB square image input named `image`, at 640 or 960 pixels, and a single raw Float32 output `[1,14,8400]` or `[1,14,18900]` respectively. It uses centered 114-value padding, rounded resized dimensions, class-score filtering and class-aware NMS before coordinate clipping. Boxes are restored to source pixels. Core Graphics interpolation has not been numerically matched to OpenCV's preprocessing, so the earlier export study's accuracy and latency values do not transfer automatically to this player. No quality score is produced here.

## Read the timing receipt

`playback.json` records every inferred frame ID and timestamp, its predicted classes/scores/boxes, decoded/inferred/rendered counts, dropped frames, per-frame prediction work, startup to the first completed prediction and first nonempty prediction and two timing distributions.

- `frame_to_overlay_ms` runs from decoded-frame eligibility to completion of the AppKit draw call, including time waiting for the single pending slot.
- `playback_timestamp_to_draw_ms` runs from the intended constant-rate playback timestamp to that draw call, so startup and late decoding remain visible.
- `dropped_before_inference` counts eligible decoded frames replaced in the one pending slot. The decoder pipe can block upstream. The player does not build an unbounded queue.
- `inference_frames_per_second` divides completed predictions by elapsed time including startup and drawing. ffmpeg resamples to the explicitly selected `--fps`, so source-frame drops during that resampling are outside this count.

Each displayed image and its boxes use the same enqueued source frame ID. The reported AppKit draw call completes before the timing sample is taken. Physical monitor scanout is unmeasured, and `display_timing_verified` stays false. `canvas.png` is a software-rendered capture of the same view. It establishes canvas composition, with no claim to be a physical-screen capture.

Use `--headless` for decoder/model checks. It records zero rendered frames and null overlay timings. The native player has a bounded local-file scope and no camera or network input.

## Repeat verification

```sh
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B tests/e2e_native_video.py \
  --output /private/tmp/native-video-QA-NEW
```

The process E2E generates its own red/black clip and checks top/bottom orientation in the captured canvas, compiles the player, checks exact restored coordinates at both resolutions and NMS before clipping on a non-square source, verifies headless timing labels, exercises the AppKit canvas and a slow synthetic predictor, checks dropped-frame conservation, and verifies the bounded launcher and refusal of overwritten outputs. The test leaves commands, JSON receipts and a canvas PNG. Pillow is needed for the pixel-level canvas assertions and is already present in the project environment.

[November 17 verification](../reports/native-video-20261117/summary.md) records the synthetic E2E and separately activated real-model operational checks. The 960 export remains an optional local artifact under `outputs/native-960-export2-20261117/model.mlpackage`. Its image size is detected automatically. The [proposed 640/960 comparison](native-640-960-proposal.md) is a separate prospective study.
