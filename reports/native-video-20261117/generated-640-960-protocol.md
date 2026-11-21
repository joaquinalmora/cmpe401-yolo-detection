# Generated-traffic 640/960 systems comparison — prospective protocol

Prepared November 17, 2026, before this comparison. Status awaiting independent review. This measures one native player's scheduling and draw-call behavior on one generated clip. The earlier 640 traffic run and 960 red/black smoke were already inspected. Model and method choices are fixed despite that exposure.

## Fixed inputs and execution

Use the unchanged generated `outputs/native-traffic-preview-20261117/traffic.mp4`, exactly 10 seconds, 960×540, 12 fps, with 120 scheduled frames at PTS `(frame_id−1)/12`. Use the final native Swift source and launcher and the existing compiled FP16 models at 640 and 960. Both exports derive from the same frozen epoch-20 checkpoint. The accompanying identity file binds every input, source and model tree hash. There is no data download or annotation access.

Run two paired blocks, in this exact order, one job at a time.

| Block | First | Second |
| --- | --- | --- |
| 1 | 640 | 960 |
| 2 | 960 | 640 |

Pause exactly 15 monotonic seconds after each of the first three jobs. The pause begins after its launcher exits, including any cleanup. Each job uses its own fresh output directory and consumed activation. Keep `--seconds 12 --fps 12 --confidence 0.25`; NMS IoU stays 0.7 and max detections stays 300. Each launcher compiles the same Swift source and uses an already compiled model, then runs AppKit. No warmups or manual interaction occur. Startup remains part of the native playback timeline.

Each job has a future timezone-aware deadline and at most 180 gross seconds, the existing 3 GB sampled process-tree RSS cap and two-thread numerical environment settings. Core ML worker threading and placement are runtime-managed. An external supervisor caps the entire four-job controller at 300 seconds and 3 GB sampled process-tree RSS, including compilation, cleanup and the three pauses. Prevent sleep only while the owned process is active. Verify PID and creation time before signaling. A time/RSS/failure stop preserves receipts and leaves remaining jobs unattempted. No failure causes a retry or replacement, and no cap is raised.

## Recorded endpoints

The primary endpoint for each run is deadline attainment over the fixed 120 scheduled frames. A frame attains the deadline only if its recorded intended PTS-to-AppKit-draw age is finite and at most `1000/12` ms (83⅓ ms). Missing, dropped, unattempted or failed frames count as zero attained deadlines. Report `attained/120` and percentage, alongside decoded/inferred/draw counts and explicitly accounted drops. The scheduled denominator remains 120 even if execution fails early.

For each successful run, report p50 and p95 of PTS-to-draw age and enqueue-to-draw age among completed draw calls, with that denominator. Report both startup-to-first-prediction and startup-to-first-nonempty-prediction separately. A null nonempty startup is retained. Use nearest-rank percentiles, `sorted[ceil(p*n)−1]`, matching the native receipt. Record first/last processed frame IDs, sampled peak RSS, native elapsed time and gross launcher time.

Show the four run rows and the within-block 960-minus-640 difference in attained-deadline percentage points, p95 PTS-to-draw age and drops. Summarize the two observed block differences descriptively. Do not report a significance test, confidence interval, equivalence, independent-device claim or method selection. Count predictions solely for scheduling/accounting validation. No detection quality metric is calculated and no output-dependent parameter changes are allowed.

Before reading endpoint aggregates, validate input/source hashes, the planned frame identity range, uniqueness and matching source PTS, `decoded=inferred+dropped`, `inferred=draw calls=frame_results count`, and consistency between per-frame timing and stored arrays. For a failed or inconsistent run retain its failure reason and the 120-frame planned denominator, disclose unmeasured latency, and stop subsequent jobs. Do not turn missing latency into an observed timing statistic.

## Interpretation and stop conditions

The comparison is conditional on this generated scene, this Mac, this process sequence and two repeated blocks. The chosen 12 fps and confidence are fixed before this execution. The previous 640 smoke showed 117 completed draws and three dropped frames on this clip. Earlier 960 smoke used a different one-second red/black clip, so its observations cannot be a comparative row. These exposures motivated this prospective operational measurement and remain disclosed.

AppKit draw completion excludes physical monitor scanout. The sandbox's window service previously logged connection errors, and canvas captures are software-rendered. State that limitation beside results. Per-frame PTS-to-draw includes native startup and scheduling backlog, while enqueue-to-draw omits earlier decode/pacing delay. ffmpeg explicitly resamples to 12 fps; the clip's 120 scheduled frames are the intended input timeline. Core Graphics preprocessing has not been numerically matched to the historical OpenCV validation path.

No accuracy comparison or real-video claim follows from this experiment. The natural-footage 30 fps study remains a separate proposal. After four jobs, or the first failure/global stop, close this comparison, report all attempted/unattempted rows and retain the immutable activation and resource receipts. No repeats, selection, retuning or further grid are part of this protocol.
