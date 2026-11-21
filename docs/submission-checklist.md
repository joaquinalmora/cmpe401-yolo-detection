# YOLO assignment readiness

In the shared course workspace, use the [submission to-do](../../HANDOFF.md#submission-to-do) for open actions, owners and deadlines. This checklist records the evidence for this project.

The September 25 brief requires baseline training, fitting analysis, at least one controlled experiment, a theory-grounded improvement cycle and GitHub reproducibility. Lecture recap page 12 requires source, trained models **or reproduction instructions**, experimental results and a comprehensive README. The two instructor-defined projects are required, 30% combined, due December 13; a separate paper/video was not found for these projects.

| Requirement | Local evidence | State |
|---|---|---|
| Train YOLO11/26 baseline | [YOLO11n 640, full 20 epochs](../reports/baseline-640-2026-10-15.md), checkpoint/CSV verification | Complete |
| Training/validation losses and fitting discussion | [Box, classification and DFL plots](../reports/training-dynamics-2026-10-15.md); no unjustified convergence claim | Complete |
| Controlled settings, quantitative comparison | [640 vs 320](../reports/resolution-comparison-2026-10-15.md), matched seed/data/optimizer/epochs | Complete |
| Theory-grounded improvement cycle | [Resolution hypothesis, evaluation, cost and conclusion](../reports/resolution-experiment-cycle-2026-10-15.md) | Complete |
| Error analysis and examples | [All 548 images, size/class analysis and six annotated cases](../reports/validation-analysis-20261015.md) | Complete |
| Additional depth | [Training × inference resolution matrix](../reports/resolution-matrix-2026-10-15.md), independently verified full-precision cached AP | Complete, exploratory validation |
| Phase2 spatial-detail study | [Pilot-selected960 versus640 on all548exposedvalidationimages](../reports/spatial-confirm-20261015/summary.md), with size/latency/falsepositive and pairedlarge-object losses | Complete, descriptive development evidence; final remainsclosed |
| Adaptive-resolution extension | [Cached oracle ceiling](../reports/adaptive-resolution-20261018/summary.md): 65.12% retained gain versus 70% required | Stopped; no deployed route or new detector pass |
| Final assessment and limitations | [One model pass and approximate cached recovery](../reports/final-test-dev-2026-10-15.md), original partial receipt/protocol deviation retained | Documented; no repeat inference |
| Paired grouping sensitivity | [Cached76prefixbootstrap and leave-one-prefix-out](../reports/spatial-cluster-20261015/summary.md), independently recomputed; no modelcalls | Complete, post-hoc unverifiedgroupingproxies; no noninferiorityclaim |
| Source and use instructions | [README](../README.md), configurations, locked dependencies and [fresh setup/reproduction limits](reproduction-review.md) | Prepared |
| Trained models OR reproduction instructions | Reproduction instructions selected; large weights/data/outputs remain ignored and local | Prepared |
| Results visible in repository | Numeric reports and figures under `reports/`; [byte-identical error/confusion copies](../reports/shareable-figure-copies-20261015.json) | Prepared |

Local artifact links under `outputs/` are evidence on this machine, not uploaded remote assets. Report figures now live in `reports/figures/` so they can accompany the repository. Source, configurations and report files are currently uncommitted; this work has not published anything. Fresh main dependency installation and selected source acceptance passed; full retraining has not been performed, and deterministic identical model bytes are not promised.

Remaining human actions:

- [ ] Review scientific claims, authorship/reflection, cited data/source attribution and the disclosed final export/cap deviation.
- [ ] Review the files for grading, package the selected local changes in the course repository and verify grader access.
- [ ] Follow the course's GitHub/Canvas submission workflow by December 13 and verify the submitted links.

No additional multi-hour experiment is required for the completed controlled cycle. Further seeds, longer runs or alternative architectures are optional development extensions; exposed final results must not drive retuning.

October 23 local preparation: [interpretation/attribution and actual export review](packaging-review-20261023.md) completed without new fits. The hash-listed sibling-layout ZIP and omitted-link classifications are a local review candidate; publication/submission and full clean-clone retraining are not claimed.

Current portability evidence: [isolated-source verification](../reports/isolated-source-20261023/summary.md) passed synthetic/CLI/config/report checks. Subsequent [fresh main-environment installation and source acceptance](../reports/fresh-main-environments-20261023/summary.md) passed; full scientific retraining is unverified. No additional Terminal action is pending.

The separate [forty-epoch horizon study](../reports/convergence-study-20261024/interpretation.md) is complete: both resolutions reached all fixed endpoints, four full AP arrays were independently reproduced, and the new cached reporter passed seven process E2E checks. Full charge 63,659.532/72,000 seconds; all owned processes ended. The added development evidence addresses finite-training uncertainty with late flattening, while retaining single-seed/schedule/exposed-validation limits. It neither proves convergence nor replaces the original final candidate. No additional fit is currently recommended.


October27 portability improvement: [standalone forty-epoch plotting](portable-horizon-report.md) now uses a source-exported80-row JSON instead of ignored run artifacts. Three process groups/six subprocess cases passed; fixed endpoint arithmetic exactly matches the retained report and both production figures were visually inspected. No new detections, AP matching, fits or final access occurred. The historical reporter’s full provenance/ledger checks remain a separate local-assets path.
