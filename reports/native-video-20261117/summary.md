# Native video player verification — November 17, 2026

The Mac player compiles and runs through AppKit, ffmpeg and direct Core ML. The generated traffic demonstration records actual predictions from the frozen course checkpoint. All media in these checks is generated. No dataset, annotation or quality score was used.

![Actual Core ML predictions on a generated traffic scene](real-640-traffic-canvas.png)

*Software-rendered capture of the native canvas. The traffic scene is generated. Boxes and scores are actual 640 Core ML predictions at confidence 0.25. This frame does not establish detection accuracy or physical display latency.*

[Watch the ten-second offline replay](traffic-prediction-replay.mp4). It combines the generated source scene with the actual recorded per-frame predictions. Skipped frames have no overlays. The replay is a derived presentation artifact. [Construction receipt](traffic-replay-receipt.json).

## Frame deadlines at 640 and 960

We replayed the same generated traffic clip at 12 frames per second in two blocks on the M4, reversing resolution order in the second block. Each scheduled frame had 83.3 ms for a fresh prediction and AppKit draw. Missing draws count as missed deadlines. The latency percentile uses completed draws only.

| Block | Input size | Frames drawn by deadline | Dropped frames | 95th percentile from scheduled frame time to draw |
| --- | ---: | ---: | ---: | ---: |
| 1 | 640 | 116/120 | 4 | 49.0 ms |
| 1 | 960 | 111/120 | 3 | 83.6 ms |
| 2 | 960 | 115/120 | 4 | 79.8 ms |
| 2 | 640 | 116/120 | 4 | 47.8 ms |

The 640 input had more time to spare in both blocks. The 960 input missed five additional deadlines in the first pair and one additional deadline in the second. This is a timing result on a single generated scene and machine. The deadline ends at the AppKit draw call. Physical display timing, detection accuracy and sustained 30 fps operation on natural video remain unmeasured. [Prespecified protocol](generated-640-960-protocol.md) · [Four-run results](generated-640-960-results.json) · [Independent timing reconstruction](generated-640-960-verification.json)

## Process checks

The test was written before implementation. Seven E2E groups pass through the compiled executable and bounded launcher. They verify centered letterbox restoration on a non-square source, source orientation in the red/black canvas capture, class-aware suppression, a 960 edge case where NMS must precede clipping, headless timing labels, a deliberately slow synthetic predictor, frame conservation, output refusal, fresh activation and sampled resource accounting. Known 640/960 predictions restore to the same independently specified source box. The 960 edge pair retains only the higher-scoring box even though clipping first would change its overlap.

The slow synthetic run drops eligible decoded frames while preserving `decoded = inferred + dropped`. Every processed frame retains its source ID, constant-rate timestamp and detections. The software PNG uses the same canvas drawing code. [Seven-group receipt](synthetic-QA.json), [640 canvas run](synthetic-window.json), [960 edge case](synthetic-960.json), [slow-predictor accounting](synthetic-slow.json), [source hashes and commands](verification.json).

## Real-model operation

| Separately activated run | Generated media | Decoded | Inferred/draw calls | Dropped | Sampled peak RSS |
| --- | --- | ---: | ---: | ---: | ---: |
| 640 headless integration | One black frame at 1 fps | 1 | 1 / 0 | 0 | 411 MB |
| 640 native canvas, initial source version | One-second red/black clip at 12 fps | 12 | 9 / 9 | 3 | 406 MB |
| 960 native canvas | One-second red/black clip at 12 fps | 12 | 9 / 9 | 3 | 400 MB |
| 640 native traffic demonstration | Ten-second generated traffic scene at 12 fps | 120 | 117 / 117 | 3 | 415 MB |

The final traffic run completed in 9.959 seconds within playback, plus separately recorded compile/supervision work. Startup to the first prediction was 0.365 seconds. Its 95th-percentile enqueue-to-draw time was 34.32 ms and intended-playback-timestamp-to-draw time was 44.08 ms. These are draw-call timings from this one generated demonstration. Physical scanout is unmeasured. Full frame identities, boxes and timing samples are preserved in [traffic playback](real-640-traffic-playback.json), with [activation/resource receipt](real-640-traffic-receipt.json).

The 960 export was made from a copy of the same frozen checkpoint, with no fitting. It uses RGB 960 input and raw Float32 output with 18,900 anchors. The original checkpoint hash remained unchanged. The native adapter validates input geometry and ten-class output shape, reads Float32 values by their recorded strides, restores source coordinates and performs class-aware NMS before clipping. [960 playback](real-960-canvas-playback.json), [960 resource receipt](real-960-canvas-receipt.json).

## Limits and preserved failures

AVAssetReader decode failed for generated H.264 and MJPEG clips in this sandbox, so the player uses the installed ffmpeg decoder. Direct `MLModel.compileModel` could not create its external temporary directory. The launcher now precompiles into its owned output using `xcrun coremlcompiler`. The first 960 export startup invoked the resolved base Python interpreter and lacked Torch. The corrected export retains the environment interpreter path. All failed activations remain in ignored outputs, including `native-coreml-smoke-20261117` and `native-960-export-20261117`.

The sandbox logged HIServices/window-service errors. The AppKit event loop and software canvas capture completed, but a physical-screen screenshot and monitor scanout were not verified. The player records this explicitly with `display_timing_verified=false`. Core Graphics interpolation has not been numerically matched to the earlier OpenCV/Ultralytics image path. Earlier deployment-study accuracy and latency values do not establish this player's accuracy or throughput. The two resolutions were operated on different generated clips and do not constitute a comparative study.

[Run the demo or repeat the checks](../../docs/native-video-demo.md). Source video, exported/compiled models and executables remain in ignored outputs. The small derived presentation replay, captures and JSON evidence are retained as portable source artifacts.
