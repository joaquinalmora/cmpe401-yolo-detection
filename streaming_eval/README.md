# How far does a detection move before you see it?

On a ten-second generated aerial clip, the native detector took long enough to draw that the typical available result was **one 12 Hz video frame old** at the next presentation instant. Projecting each detected box forward using two past observations improved road localization in all four archived runs. At the measured delay, projection improved box alignment and recovered no additional road matches at the 0.50 IoU threshold.

The original native inference mode shows its detections on the same delayed image used for inference. This evaluation simulates a different display in which video advances independently and the most recent result remains visible. Its inputs are the actual Core ML detections, source timestamps and AppKit draw ages already recorded on this clip. At each 12 Hz presentation instant, the replay projects the freshest result whose archived draw has already completed forward to the current scene time. The new native comparison mode implements this replay and displays both overlays on the independently advancing scene. Live inference with compensation would require measuring the combined processing and draw overhead. [Native movies and real-motion control](../reports/streaming-native/README.md)

## Results

Each row covers the same 934 eligible moving-vehicle instances across 120 presentation instants. Localization is the sum of the IoU of matched boxes divided by 934, giving misses zero credit. “Source PTS” preserves the model’s dropped frames and removes processing delay. The 1 s column includes the measured draw delay plus one deliberately added second.

| Archived run | Input | Source PTS localization | Measured draw, held → projected | Extra 1 s, road matches held → projected | Extra 1 s, projected FP / FN |
|---|---:|---:|---:|---:|---:|
| 1 | 640 | 0.857 | 0.815 → 0.843 | 0 → 730 | 122 / 204 |
| 2 | 960 | 0.898 | 0.817 → 0.872 | 0 → 732 | 214 / 202 |
| 3 | 960 | 0.889 | 0.813 → 0.866 | 0 → 732 | 203 / 202 |
| 4 | 640 | 0.857 | 0.815 → 0.843 | 0 → 730 | 122 / 204 |

With measured draw delays, road true positives stayed at 886, 886, 877 and 886. The larger input produced tighter projected boxes and roughly twice as many false positives in the road region (190–192 vs. 97 per run). Parked-car F1 stayed unchanged within each timing condition. The extra-delay control left the overlay blank for the first 17–18 presentation instants. Even with projection, 202–204 moving-vehicle instances were missed over the clip. Full counts, timing, input hashes and metrics are in [results.json](results.json).

The geometry adapter independently reconstructs opaque car and van silhouettes, including rotated parked cars and partially visible entries. Its pixel check compared every visible box to the original painter on all 120 frames. The evaluation region excludes road-edge entries, and the native detector’s car and van labels share one vehicle category. All four runs use the same scenery and constant-speed traffic. Their differences describe this replay, and transfer to natural footage, turning vehicles or occlusions needs new evaluation. [Evaluation protocol](PROTOCOL.md)

## Reproduce

Run from the detection repository with its existing Python environment (Pillow is used for fixture geometry). The scorer reads the archived JSON traces and uses CPU only.

```sh
.venv/bin/python streaming_eval/check_replay.py
.venv/bin/python streaming_eval/check_projection.py
.venv/bin/python streaming_eval/check_clipping.py
.venv/bin/python streaming_eval/check_geometry.py
.venv/bin/python streaming_eval/evaluate.py > /tmp/traffic-streaming-results.json
diff -u streaming_eval/results.json /tmp/traffic-streaming-results.json
```

The hand-scored checks cover startup blanks, inference gaps, exact arrival times, class filtering, a cropped vehicle and the two-observation requirement for motion correction. A separate edge-crossing example verifies visible-box IoU, false-positive region membership after clipping, and removal of fully off-screen predictions. The geometry check verified 1,920 visible object boxes. The full replay takes the detector’s previously computed outputs as input. The corrected frame-edge handling clipped 250 partially visible projected car/van boxes across the four measured-delay runs. With an added second, it clipped 354 and dropped 52 fully off-screen boxes. All road and parking counts and scores reproduced exactly; the regenerated JSON shared the original SHA-256 `6b2beac6520b016bad51a50b9e9714ba00638d691409bc2eab0595c7ae95ee9d`.

To score an annotated synthetic scene of your own, pass `--scene annotations.json --trace playback.json`. The annotations contain `fps`, a `frames` array of per-frame half-open `[x1,y1,x2,y2]` boxes, and a `regions` mapping from a region name to its rectangle. Supply `frame_size` as `[width,height]` to clip truth and predictions to the image. Older annotations without dimensions retain unbounded coordinates. The trace uses the same per-frame source timestamp, draw age and prediction fields as the archived native traces. The car/van class filter and matching rules stay fixed. See [the hand-scored example](check_replay.py).

The question of measuring detections against the scene at result availability follows prior streaming-perception work. This fixed-threshold, single-clip replay uses its own scoring protocol. [Li, Wang and Ramanan, ECCV 2020](https://arxiv.org/abs/2005.10420)
