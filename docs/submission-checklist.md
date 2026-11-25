# YOLO project: deliverable checklist

Instructor-defined project 1 (with time series, 30% of the course combined), due December 13, 2026. The brief asks for a baseline, fitting analysis, at least one controlled experiment, a theory-grounded improvement cycle, optional multi-version comparison, and reproducible results on GitHub. Open actions, owners and deadlines are in the [course handoff](../../HANDOFF.md#submission-to-do).

| Brief part | Evidence | State |
| --- | --- | --- |
| I. Baseline | [YOLO11n at 640, 20 epochs](../reports/baseline-640-2026-10-15.md): 0.149 validation mAP50–95, with precision and recall | Done |
| II. Loss curves and fitting analysis | [Training and validation losses](../reports/training-dynamics-2026-10-15.md), and the [40-epoch horizon study](../reports/convergence-study-20261024/interpretation.md) | Done |
| III. Controlled experiment | [640 vs 320 input resolution](../reports/resolution-comparison-2026-10-15.md), matched seed, data and schedule | Done |
| IV. Improvement cycle | [Resolution hypothesis, evaluation and conclusion](../reports/resolution-experiment-cycle-2026-10-15.md); [GPU retraining](../reports/gpu-retrain-20261121/summary.md) | Done |
| V. Multi-version comparison (optional) | [YOLOv8s, YOLO11s and YOLO26s](../reports/versions-20261123/summary.md) with the same settings: accuracy, size, training time and Neural Engine speed | Done |
| Test set | October final: [YOLO11n at 640](../reports/final-test-dev-2026-10-15.md), 0.122 test-dev mAP50–95. November final: [YOLO11s at 960](../reports/final-candidate-20261124/summary.md), 0.216, chosen on validation and scored once | Done; both reported side by side |
| Error analysis | [All 548 validation images by object size and class](../reports/validation-analysis-20261015.md) | Done |
| Deployment (beyond the brief) | [Edge study](../reports/edge-deployment-20261027/summary.md), [native Mac player](native-video-demo.md), [streaming evaluation](../reports/streaming-native/README.md) | Done |
| Reproducible GitHub repository | [README](../README.md), configurations, locked dependencies, [reproduction notes](reproduction-review.md), Kaggle notebook builder and process tests | Done; weights and data stay out of Git and are reproducible from the instructions |

## Remaining, all for the owner

- [ ] Read the claims, the reflection and the attribution of data and models.
- [ ] Decide grader access to the repository (currently private).
- [ ] Optional: submit predictions to the VisDrone `testset-challenge` server for the class competition. This needs an account on the VisDrone site.
- [ ] Submit through Canvas by December 13 and check the links.

The project is closed to further training and test passes (owner decision, November 24).
