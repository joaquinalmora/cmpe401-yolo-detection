# YOLO version comparison and a new final candidate — protocol (November 23, 2026, before training)

Independent review: approved with changes, all applied below.

Owner approval (November 23, 2026): run the brief's optional Part V version comparison and give one new, separately frozen model a single test-dev pass.

## Part V: version comparison

Train **YOLOv8s** and **YOLO26s** with the same training settings as the [GPU retraining](gpu-retrain-20261121.md) run of YOLO11s: COCO-pretrained small model, 100 epochs, image size 640, batch 16, seed 401, Ultralytics 8.4.163 defaults, one Kaggle T4, the same embedded data conversion and label-hash check. The YOLO11s run from November 23 is the third arm; it is not rerun. Each arm runs from its own built, hashed copy of the kernel. `optimizer=auto` resolves by iteration count, so each receipt records the optimizer actually used (YOLO11s used MuSGD at 0.01). The architectures differ in head and loss as well as backbone; YOLO26 is NMS-free, so the scorer's NMS IoU does not apply to it and its cap of 902 detections is a different operating point. The table says so.

| Pretrained weights | SHA-256 |
| --- | --- |
| `yolov8s.pt` | `1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a` |
| `yolo26s.pt` | `646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b` |

The structured comparison table reports, for each final-epoch checkpoint: validation mAP50–95, mAP50, precision and recall from the frozen scorer; parameters and Core ML package size; Kaggle training time; and median PyTorch-CPU and Neural Engine latency from the edge benchmark, run back to back in one session. One seed per version, so differences are descriptive.

## Higher-resolution candidate

The [spatial-detail study](../reports/spatial-confirm-20261015/summary.md) found that 960-pixel inference raised small-object recall. One extra run trains **YOLO11s at image size 960** on one T4 with the same settings otherwise, which avoids multi-GPU non-determinism and a hardware confound. Scaling the measured 2.9 h by pixel count gives about 6.5 h; data loading may add more. The kernel stops at an epoch boundary when the next epoch would pass 10.5 hours, and its receipt marks a run with fewer than 100 epochs as partial.

## Choosing the new final candidate (validation only)

The candidate pool is fixed now: the final-epoch checkpoints of YOLO11s at 640, YOLOv8s at 640, YOLO26s at 640 and YOLO11s at 960. Each is scored on validation with the frozen scorer [`score_gpu_candidate.py`](../score_gpu_candidate.py) at its training image size and cap 902. The scorer's hash is committed with this protocol. **The highest validation mAP50–95 becomes the new final candidate.** The selection, its checkpoint hash and its scorer settings are committed before any test-dev scoring. A partial run stays in the pool with its epoch count stated.

## Single test-dev pass

The chosen checkpoint is scored once on VisDrone2019-DET **test-dev** (1,610 images, public labels) with the frozen scorer, split `test`, at its training image size, with both detection caps declared now: **902 (primary, matching validation)** and **300 (matching the October test-dev reconstruction)**. The scorer creates its claim file exclusively before inference, so a second pass is refused. The October 15 YOLO11n test-dev result (0.122) stays as recorded.

The decision to try a new final was made after the October test-dev number was known. Neither test-dev number is picked as the better result. They are reported side by side as two separately frozen candidates, not as a tuned sequence.

The brief's competition uses `testset-challenge`, whose labels are only available through the VisDrone evaluation server. Submitting predictions there is an external action that needs the owner's separate decision.

## Reporting limits

Validation was used for selection, so the selected model's validation score is optimistic. Its own test-dev number is the unbiased estimate for that model. Every comparison is single-seed. These results are not comparable with challenge-server numbers, which use a different split and the official evaluation tool, and no claim is made about class ranking. Latency at 960 is compared with 640 only with that caveat stated.
