# Selective-resolution feasibility — October 18, 2026

**Stopped at the predeclared oracle ceiling.** With at most137 additional960 passes across548 already-exposed validation images, even label-informed selection retains only **1484/2279 = 65.12%** of the full960 net small-object-match gain. The frozen target was70%. No deployable ranking rule was evaluated, and no conditional detector timing/inference was launched.

| Converted-label diagnostic | Small matches /26,586 | Small recall |
| --- | ---: | ---: |
| Always640 |6199|23.317%|
| Always960 |8478|31.889%|
| Oracle: at most137 additional960 calls |7683|28.899%|

The oracle ranks positive per-image signed gains using actual labels, with a frozen filename-hash tie rule. It is an optimistic bound for this particular image-level640→960 switching design, fixed quarter-image budget and frozen detections. It cannot be deployed. It rules out meeting the declared70% retention goal for this design; it does not prove that adaptive detection, different budgets, tiling or other models cannot work. Those alternatives were not searched after this outcome.

All historical base counts reproduced before the calculation: small6199→8478/26586, large886→867/1068, unmatched predictions7631→9197; recorded960/640 latency ratio1.9888766678. Cost accounting includes the initial640 call on every image plus960 calls on selected images. Cached timing excludes new routing overhead and is not a measured live router.

The fixed prediction-only rule and high-confidence explanatory control were deliberately not calculated after the ceiling failed. Converted-label FP/ignored-region equivalence to the official VisDrone evaluator remains unresolved; no official score or final eligibility is claimed. Filename prefixes are76 grouping proxies, not verified independent scenes. Test-dev stays closed.

The successful bounded worker took2.627s, peak sampled process-tree RSS0.886GB. The first0.467s attempt refused a historical helper mismatch before scientific analysis. Matching original code-snapshot bytes and their receipt resolved historical provenance; originals were not replaced. Both attempts remain charged to the new ledger. No model import, new inference, training, test-dev scoring or source/config retuning occurred.

[Frozen method](../../docs/adaptive-resolution-pilot-20261018.md) · [Full result](result.json) · [Verification](verification.json). Historical execution evidence: `outputs/adaptive-resolution-verified-20261018`; initial refusal: `outputs/adaptive-resolution-20261018`.
