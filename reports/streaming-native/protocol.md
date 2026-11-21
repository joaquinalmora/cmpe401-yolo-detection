# Native comparison and real-motion replay

## Native generated-scene demo

Use archived 640 run 1, selected by capture order. Replay its raw post-NMS car/van detections and measured AppKit draw ages under the held and causal projection rules in the existing streaming protocol. Show the same advancing source image with both overlays at each of the 120 original presentation instants. Demonstrate the measured condition and the existing deliberately added 1 s control. Compare all per-tick native box coordinates and source IDs with the independent Python replay. Verify the emitted movies’ frame counts, timing, startup blanks, differing overlays after warmup, plus a decoded frame. The standalone comparison mode consumes recorded inference and performs no new model call.

## Real drone-derived trajectories

Use Riehl et al.’s public Derendingen 25 Hz drone experiment. Before running any comparisons, select the full VEHICLE_1 and VEHICLE_2 filtered tracks in DJI_0933 and DJI_0943 (two authors’ example recording IDs). Use the supplied state1/state2 Cartesian positions in metres as references. A controlled observation is an exact, delayed copy of that same track position. Identities are known in this test. For a 2-frame (80 ms) and 25-frame (1 s) delay, hold the delayed position or project from it and the position 12 frames (0.48 s) earlier. Include every frame with all three positions and measured support at each anchor and reference. Report excluded frames and median/95th-percentile Euclidean error by recording and pooled. No parameter selection follows scoring.

Define stopped instances by speed ≤ 0.5 m/s over the preceding 12 frames at the evaluation time. Define turning instances by a ≥ 10° heading change across two consecutive 12-frame displacements, both at ≥ 1 m/s. Report these as descriptive strata and include zero-support cases and losses. Same trajectories, derived from footage with smoothing, serve as observations and references. This isolates motion propagation under known latency and association. It does not measure detector accuracy or prove live native performance on the raw recordings.

## Supplemental stop coverage

The four prespecified tracks contained no supported stopped instants at the frozen threshold. Before examining any other tracks, extend the same analysis to vehicles 1 and 2 in every other recording listed in Table 1 of the authors’ three driving experiments (DJI_0934, DJI_0939, DJI_0940 and DJI_0944). These eight tracks form a separate descriptive supplement. Preserve the original study and its empty stopped stratum, all thresholds, support requirements and estimators. Report the full supplement even if stopped cases remain absent.
