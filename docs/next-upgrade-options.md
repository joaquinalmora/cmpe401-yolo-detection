# Deployment progress and next options

November 17, 2026. The frozen 640-pixel course candidate has a [native Mac player](native-video-demo.md), a [playable replay on generated traffic](../reports/native-video-20261117/traffic-prediction-replay.mp4) and [verification at 640 and 960](../reports/native-video-20261117/summary.md). The data-free CI workflow exists. The closed VisDrone test-dev assessment remains the final course evaluation.

| Priority | Direction | Evidence and decision |
| --- | --- | --- |
| 1 | Measure frame deadlines at both input resolutions | Completed on generated traffic. [Four-run comparison](../reports/native-video-20261117/summary.md#frame-deadlines-at-640-and-960). The same generated scene and model weights isolate the resolution change for this local playback workload. |
| 2 | Check sustained 30 fps playback on aerial footage | The [natural-footage proposal](native-640-960-proposal.md) specifies clip provenance, matched exports and timing endpoints. It requires an available clip, a target display and verified preprocessing before timing. |
| 3 | Consider tiled inference only for a defined use case | The earlier [tiling pilot](../reports/spatial-detail-20261015/summary.md) improved small-object recall but exceeded its runtime gate. Revisit only with a concrete frame budget and a new evaluation question. |

The [edge report](../reports/edge-deployment-20261027/summary.md) gives the single-image runtime evidence. The [spatial study](../reports/spatial-confirm-20261015/summary.md) gives the earlier labeled quality comparison. A new footage demo can illustrate behavior. Any fresh accuracy claim needs independently defined evaluation data and a reviewed protocol.
