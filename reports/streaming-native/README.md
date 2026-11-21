# How far behind is the box?

[![The held boxes trail the moving cars; the projected boxes follow them](poster.png)](plus-one-second/comparison.mp4)

On the left, amber boxes stay where the detector last placed them. On the right, cyan boxes move at the velocity estimated from two available detections. Both panes show the same video frame. At the four-second mark in the stress test, the video has advanced 1.083 seconds beyond the source image for the latest boxes.

[Watch the measured-delay replay](measured/comparison.mp4) · [Watch the added-one-second stress test](plus-one-second/comparison.mp4)

## Native demonstration

The Swift compositor reads the original Core ML detection list and presentation-to-draw time from an archived 640-pixel Mac run. At each decoded source presentation timestamp it selects the newest result that would already be available. Both panes wait for the same first result. After warmup, the right pane estimates motion by matching to a previous available result. The movies include occlusion-free generated footage, its original 12 Hz timeline, and the model’s real misses and duplicate boxes. Overlay replay performs zero new inferences.

| Generated scene, 934 eligible road instances | Held matches | Projected matches | Held localization | Projected localization | Held FP | Projected FP |
|---|---:|---:|---:|---:|---:|---:|
| Measured draw delays | 886 | 886 | 0.815 | 0.843 | 98 | 97 |
| Measured delays plus 1 s | 0 | 730 | 0.000 | 0.652 | 862 | 122 |

Localization is the sum of matched box IoU divided by all eligible instances. With measured draws, projection made the boxes fit better. The deliberately delayed run makes this visible and still misses 204 moving-vehicle instances. The preview and export both use the native compositor. The original detector runs and the new movie exports measure different operations. These results do not include fresh detector or display scanout timing. [Original four-run comparison](../../streaming_eval/README.md)

## Does the motion assumption hold on real driving?

A separate controlled analysis used vehicle tracks extracted from drone recordings in Derendingen, Switzerland. It compares a deliberately delayed observation of a known car’s center with its current center. Each observation and reference comes from the authors’ smoothed trajectory. The experiment measures position error in metres and assumes perfect vehicle association. No YOLO predictions were made on these recordings. [Riehl et al., dataset and video provenance](https://doi.org/10.5281/zenodo.15124431) · [Authors’ description of the driving experiments](https://pmc.ncbi.nlm.nih.gov/articles/PMC12302142/)

We froze the first two vehicle IDs and two recording IDs before scoring. The primary sample had 30,068 track-frames across four tracks. The separate follow-up reused those two vehicle IDs in every other recording in the authors’ Table 1 after the first sample yielded zero stopped instances. Across the six recordings, the unit counted below is one eligible vehicle at one presentation instant. Adjacent frames of the same car are dependent.

| Sample and condition | Eligible track-frames | Median held → projected | 95th percentile held → projected |
|---|---:|---:|---:|
| Primary, 80 ms | 29,861 | 0.290 → 0.016 m | 0.458 → 0.033 m |
| Primary, 1 s | 29,766 | 3.617 → 0.437 m | 5.712 → 0.953 m |
| Primary, turning at 1 s | 44 | 1.833 → 0.320 m | 3.360 → 0.886 m |
| Supplemental, all at 1 s | 58,757 | 5.329 → 0.784 m | 7.293 → 1.373 m |
| Supplemental, turning at 1 s | 175 | 4.797 → 1.644 m | 5.311 → 2.616 m |
| Supplemental, stopped at 1 s | 302 | **0.145 → 0.219 m** | **0.504 → 1.007 m** |

The failure is actionable. When a car slows to a stop, velocity estimated from the previous half-second can carry its box beyond the car. In the stopped subset, the one-second projected error at the 95th percentile reached one metre. At 80 ms in the same supplemental set, the stopped median fell from 0.013 to 0.011 m, while the 95th percentile rose from 0.036 to 0.037 m. Stops use the frozen ≤0.5 m/s threshold. These values characterize the supplied smoothed tracks, and their precision includes smoothing assumptions. [Frozen protocol](protocol.md) · [Primary breakdown and source checksums](real-motion.json) · [Supplemental breakdown and source checksums](real-motion-supplement.json)

## Run or verify

The two MP4s play directly. To run the native comparison on macOS, use Python, the Swift toolchain and FFmpeg. Run from the detection repository. The original source video and native trace are included.

```sh
.venv/bin/python native_video.py compare \
  --video reports/streaming-native/source-traffic.mp4 \
  --trace reports/native-video-20261117/systems-run-1-playback.json \
  --extra-delay-ms 1000 --output outputs/comparison-window --preview
```

Omit `--preview` to export the comparison MP4 and full per-frame JSON into a fresh output directory. Set `--extra-delay-ms 0` for measured timing. The input video is matched against the archived source checksum. The launcher checks that its actual decoded presentation timestamps agree with the trace’s original frame clock.

```sh
.venv/bin/python streaming_eval/check_native.py reports/streaming-native/measured
.venv/bin/python streaming_eval/check_native.py reports/streaming-native/plus-one-second
.venv/bin/python streaming_eval/check_real_motion.py
.venv/bin/python streaming_eval/real_motion.py --tracks /tmp/derendingen --fetch > /tmp/real-motion.json
diff -u reports/streaming-native/real-motion.json /tmp/real-motion.json
.venv/bin/python streaming_eval/real_motion.py --tracks /tmp/derendingen --fetch --supplement > /tmp/real-motion-supplement.json
diff -u reports/streaming-native/real-motion-supplement.json /tmp/real-motion-supplement.json
```

Each movie check compares all 120 Swift timestamps, source IDs, class labels, confidences, box coordinates and regional scores with the independent Python implementation. It also decodes the H.264 stream to verify timing, dimensions, frame count and distinct overlay colors. The AppKit preview processed all 120 source instants. The source CSVs for the real-motion evaluation are available from the authors’ repository at a pinned Git revision and are verified against the individual Git blob IDs. [Authors’ data repository](https://github.com/DerKevinRiehl/trajectory_analysis/tree/aab1d03369acd2516261166cdbeebda621ffb0fd/data_trajectories/4_kalman_filtered)
