# Streaming evaluation protocol

The question is how often a box describes the vehicle’s *current* location on an independently advancing video feed. The native demo draws its source image and predictions together. This replay models a separate live overlay using the draw times captured by the native app. Scanout and camera capture latency are outside the measurement.

## Timing

Use the four archived native runs in capture order (640, 960, 960, 640). At all 120 original presentation instants (12 Hz for ten seconds) use the freshest inferred source frame already available, holding its entire detection list, including empty lists, until a newer one qualifies. A result arriving exactly at the evaluation instant is available. Until the first eligible result the overlay is blank, and every eligible object is missed. Score three conditions with identical box lists and source-frame IDs.

- **Source PTS** makes each observed result available at its original presentation instant. This preserves the run’s skipped frames.
- **Measured draw** makes a result available at source PTS plus its recorded per-frame playback-timestamp-to-AppKit-draw age.
- **Draw plus one second** adds 1,000 ms to every measured draw time to exercise the scorer under deliberate staleness.

## Geometry and matching

Fixture dimensions are 960 × 540. Ground truth is the axis-aligned envelope of the opaque painted body and four wheels. Exclude the translucent offset shadow. Use Pillow’s inclusive raster endpoints converted to half-open pixel edges, the original mirror and 90° rotation, the same rounded paste origin and the generator’s wrapped lane positions. Clip boxes to the image before overlap calculations. The original painter draws moving vehicles over fixed scenery. No moving sprites overlap in their lanes. The seven parked vehicles occupy separate stalls and the tree canopies do not intersect their opaque boxes.

- Primary **road** region uses moving vehicle centers in x ∈ [40,920), y ∈ [195,400). The margins exclude partial entries and exits from the primary denominator.
- Secondary **parking** region uses the seven parked cars in x ∈ [470,925), y ∈ [14,145). Each region is reported separately.
- Treat the native post-NMS car and van labels (3 and 4) as one category. Use every retained detection from those classes at the archived confidence cutoff. Downstream score measures localization of these vehicles without distinguishing their body types.
- Process predictions by descending confidence. Assign each to the unmatched visible truth box with greatest IoU when IoU ≥ 0.50. Ties resolve in annotation order. For each region, a matched box inherits the truth box’s membership. Discard fully off-screen predictions. An unmatched visible prediction counts as a false positive if the center of its image-clipped box is inside the region. A matched edge vehicle outside both regions is ignored. Report one-to-one true positives, false positives, false negatives, micro-F1, and summed matched IoU divided by all eligible truth instances (a miss earns zero).
- Report initial blank instants and held-result age (source PTS to current presentation instant), excluding blanks from ages. Compare within each run. The same ten seconds recur and adjacent frames are dependent. There is no independent-scene uncertainty estimate and no model-quality extrapolation to natural footage. The delayed control includes the additional blank startup period.

Rules fixed before inspecting score outputs. The independent adapter pins the fixture generator SHA-256 and validates the archive timestamps, source length and operating point. The synthetic arithmetic check is separate from the four native receipts.

## Exploratory motion correction

After the held-overlay scores were computed, freeze a separate intervention before viewing its results. Use only current and earlier detector boxes available at the draw instant. At each new result, select the available earlier source frame nearest to 0.5 seconds behind, allowing a separation from 0.25 through 0.75 seconds. Prefer the more recent source time on a tie. Match car/van predictions one-to-one, descending current confidence, to the available reference boxes with greatest IoU ≥ 0.10. Estimate each matched box's center velocity from that pair and translate the current box by velocity × elapsed source age, capped at 1.25 seconds. Translation preserves its size and confidence. Intersect the translated box with the image before scoring. Unmatched predictions, including the warmup before an eligible history exists, hold position. No truth coordinates, lane IDs, class-specific speeds or future frames enter association or projection. Apply the same rule to measured draw and draw plus one second. Compare road and parked outcomes against the corresponding held results, and retain losses. This uses the same clip previously inspected for the hold comparison, so an independent clip is needed to establish generalization.
