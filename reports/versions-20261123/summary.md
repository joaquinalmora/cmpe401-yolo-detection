# YOLO version comparison (Part V)

Three small YOLO versions trained with the same settings on a free Kaggle T4: COCO-pretrained, 100 epochs, image size 640, batch 16, seed 401, Ultralytics 8.4.163 defaults. All numbers are on the VisDrone validation split, using each run's final-epoch checkpoint. [Protocol](../../docs/versions-and-final-20261123.md)

| | YOLOv8s | YOLO11s | YOLO26s |
| --- | --- | --- | --- |
| mAP50–95 | 0.2239 | 0.2208 | **0.2254** |
| mAP50 | **0.3925** | 0.3852 | 0.3923 |
| Precision | 0.525 | 0.520 | **0.531** |
| Recall | 0.387 | 0.386 | **0.391** |
| Parameters | 11.1 M | **9.4 M** | 10.0 M |
| Core ML package | 21 MB | **18 MB** | 18 MB |
| Training time (T4) | 3.1 h | **2.9 h** | 3.7 h |
| PyTorch, 2 CPU threads (median) | 68.8 ms | **65.9 ms** | 66.2 ms |
| Core ML FP16, Neural Engine (median) | **9.7 ms** | 9.8 ms | 10.3 ms |
| mAP50–95 on the Neural Engine | **0.2237** | 0.2205 | 0.2191 |

Accuracy uses the frozen scorer (confidence 0.001, NMS IoU 0.7, at most 902 detections per image). Latency comes from the edge benchmark on an Apple M4, with all three models timed back to back in one session. Each benchmark run first reproduced its model's validation score exactly.

## What the comparison shows

- **The three versions are within 0.005 mAP50–95 of each other.** With one seed each, that gap is too small to rank them. YOLO26s scored highest and YOLO11s lowest.
- **YOLO11s is the most efficient:** the fewest parameters, the smallest export and the shortest training time, for nearly the same accuracy.
- **All three run at about 10 ms per image on the Neural Engine.** YOLOv8s and YOLO11s keep 99.4% and 99.3% of their PyTorch accuracy after the FP16 export.
- **YOLO26s keeps less after export (96.6%).** Its NMS-free head is exported as part of the model and returns at most 300 finished boxes, so on the Neural Engine it runs at a different operating point from the other two. NMS IoU does not apply to it, and the 902-detection cap is a different limit than for the NMS models.

## Run details

- All three used MuSGD with learning rate 0.01 and momentum 0.9, which `optimizer=auto` picks above 10,000 iterations (from each training log).
- All runs completed 100 of 100 epochs. Every label check and pretrained-weights hash check passed before training. Every downloaded checkpoint matches its Kaggle receipt.
- The edge benchmark's raw-output agreement step does not apply to YOLO26s, because its export returns final boxes instead of raw anchors. Its four timing and accuracy steps completed and are recorded separately.

[Validation scores](validation-scores.json) · Kaggle receipts: [YOLOv8s](yolov8s-kaggle-receipt.json), [YOLO26s](yolo26s-kaggle-receipt.json), [YOLO11s](../gpu-retrain-20261121/kaggle-receipt.json) · Training histories: [YOLOv8s](yolov8s-training-history.csv), [YOLO26s](yolo26s-training-history.csv), [YOLO11s](../gpu-retrain-20261121/training-history.csv) · Edge results: [YOLOv8s](yolov8s-edge.json), [YOLO11s](yolo11s-edge.json), [YOLO26s](yolo26s-edge-steps.json)
