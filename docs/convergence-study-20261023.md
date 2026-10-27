# Prospective forty-epoch TRAIN/validation horizon study — October 23, 2026

**Prospective source-bound design. Preparation is not activation.** The user already authorized worthwhile Astra-reviewed continuation with “all time you need,” reaffirmed by the instruction to work now. Astra judges this finite study worthwhile. Use that current authorization with a fresh absolute cutoff and 20-hour cap; do not invent another permission gate from assistant-written daytime-only summaries. This is a new bounded development question, not continuation or repair of the exposed final assessment. The historical 640-pixel final candidate, test-dev closure and all earlier positive/negative evidence remain unchanged.

## Question and endpoints

The recorded 640-pixel run reached its best validation result at its last trained epoch, so twenty epochs did not establish convergence. Test whether validation performance changes between epochs 20 and40 **within each fresh forty-epoch trajectory** at 640 and 320 pixels. Both begin from the original released YOLO11n pretrained bytes; neither resumes a historical trained checkpoint.

Primary endpoint: full-precision validation mAP50–95(epoch 40) minus mAP50–95(epoch 20), separately for each resolution. Also retain mAP50, per-class AP, precision/recall, all training/validation losses and actual learning rates. Report every endpoint, including regressions and incomplete runs; no positive-result gate or model promotion is implied. One seed cannot establish seed robustness, and forty epochs cannot establish an absolute convergence ceiling.

The linear learning-rate schedule depends on total epochs: the new forty-epoch trajectories have different first-twenty-epoch schedules from the historical twenty-epoch runs. Therefore their differences are not a pure continuation effect. Historical comparisons remain descriptive and separately labeled. Do not select another best epoch, change the frozen final candidate, repeat final inference or use final outcomes for a new choice.

## Fixed controls and information boundary

- Two sequential fresh trajectories: 640 first, then 320; 40 epochs each; seed 401, batch 2 and nominal batch 2.
- Original `yolo11n.pt` SHA-256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`.
- Original optimizer, warm-up, augmentations, loss and deterministic settings from the existing baseline/resolution320 YAML files. Explicitly retain AdamW, `lr0=0.000714`, `lrf=0.01`, linear schedule, weight decay 0.0005, warm-up 3 epochs, no mosaic close and no early stopping within 40 epochs.
- CPU, two numerical threads, batch 2, local inputs only, no automatic package installation or network. Any OOM-driven batch change or nonfinite loss/fitness ends incomplete; no automatic scientific retry or recovery.
- Training receives only the original 6,471 TRAIN and 548 validation images/labels. Generated dataset YAML contains `train`, `val`, `names` and `path`; no test or download field. Preparation hashes images and labels without model initialization, inference, quality scoring or accessing test-dev files. Reconstruct exact split-directory membership before and after each stage: added/missing images, unmatched labels and symlinks refuse without redraw. Generated Ultralytics label caches reside beside the split directories and are not dataset members.
- Requested workers remain 1, matching the historical wrapper. Installed Ultralytics resets CPU workers to 0 before loader construction. Both historical logs explicitly report `Using 0 dataloader workers`; this study asserts actual training-loader workers 0 and records requested and resolved values. Historical `args.yaml` alone is insufficient to establish the effective loader count.
- Every validation reasserts `max_det=902`, confidence0.001, NMS IoU0.7 and split`val` on both trainer and validator. Record actual values for every epoch. These remain converted-label Ultralytics metrics, not official VisDrone challenge scores; omitted ignore regions are not reconstructed here.

### Private dataset and label-cache isolation

`cache=false` disables image caching; it does **not** disable Ultralytics' label caches. The installed dataset loader reads/writes `labels/train.cache` and `labels/val.cache` beside its dataset, using path/size/modification metadata rather than these study SHA-256 bindings. Existing original label caches must neither override the newly bound labels nor be overwritten by this study.

Preparation therefore copies only the bound TRAIN/validation images and raw label files into a fresh `dataset/{images,labels}/{train,val}` beneath the new prepared output. The generated `data.yaml` points at that private view. No original label-cache file is copied, loaded, deleted or changed. Images **and** labels are ordinary independent copies, not hard links or symlinks: the installed image verifier can repair and re-save a JPEG, so hard links would risk changing an original file. Copies must match every raw source byte/hash and exact relative membership. Preparation checks space for the full copy plus a five-GB reserve.

Both the raw-source `inventory.json` and private `view-inventory.json` are hash-bound and checked before and after each stage. They are also rechecked after the loader's initial verification/cache construction and before the first training update. A repaired or otherwise changed copied image therefore ends the stage incomplete immediately, with original data preserved. Private label caches must be absent before the first activation; the first trajectory can create fresh study-owned caches for the unchanged private view. The second trajectory can reuse those study-owned caches. Ordinary raw image/label inventories remain exact; generated caches live outside their split directories. A synthetic process check proves original cache preservation, fresh private cache paths, independent copied inodes, raw/view byte equality and refusal of a post-copy label mutation.

## Exact endpoint retention and metric precision

Installed Ultralytics uses zero-based checkpoint numbering and its periodic-save condition fires at zero-based epoch multiples. `save_period=20` would not retain exactly human epochs 20 and40. The new trainer saves explicit `endpoint-20.pt` and `endpoint-40.pt`, carrying zero-based epochs 19/39 and human epoch numbers 20/40. It stores full-float EMA parameters and optimizer/scaler/scheduler state from the same completed epoch, with no selected-best artifact or additional evaluation pass. The training facade's ordinary final reload uses the predetermined final numbered checkpoint and performs no further inference.

The installed validator rounds its returned training metrics to five decimal places. The new validator retains `metrics.results_dict`, per-class AP arrays and validation loss values before that return rounding. At the two endpoints it additionally records full-precision post-NMS prediction arrays, corresponding target boxes/classes and image identity/shape from those same existing validation passes. Coordinates are explicitly labeled as letterboxed evaluation-grid xyxy, matching the arrays consumed by the validator. No coordinates/confidences are deliberately rounded. These JSONL files support later cached analysis without repeated model inference.

Each epoch retains the actual train losses, learning rates, validation settings and full-precision metric summary. Only the predetermined epochs are endpoints. Final automatic best-checkpoint validation/stripping is disabled because every epoch was already evaluated. The original final candidate is not touched.

## Immutable resource family and activation

One fixed 72,000-second family (20 hours) includes:

| Charge | Ceiling |
| --- | ---: |
| Conservative preparation/QA debit |1,800 seconds|
| New 640 trajectory |54,000 seconds (15 hours)|
| New 320 trajectory |15,300 seconds (4 hours 15 minutes)|
| Controller/reporting reserve |900 seconds|

Charge greater measured controller/reporting overhead if necessary. Preserve stage receipts and arithmetic; never reset a ledger or reuse an activation. Each worker uses at most two numerical threads and sampled aggregate owned-tree RSS 3,000,000,000 bytes. This is sampled resource supervision of trusted workers, not a kernel-enforced reservation. A slow trajectory can end incomplete before its 40 epochs; remaining time does not authorize an extension or retry.

The first implementation supports a **continuous current twenty-hour window** only. No pause/resume, split-window continuation or retry is implemented. The user supplied current open-ended availability for worthwhile reviewed stages. Record that actual instruction and a fresh bounded absolute cutoff at activation; preparation alone does not consume or reset an activation. A fresh single-use activation binds the manifest hash, current authorization timestamp, expiration at least twenty hours away at launch (include a small launch margin), exact 72,000-second cap, CPU/memory limits and the actual user instruction. The run command refuses consumed activations and existing ledgers. It acquires the shared compute lock and time-series training locks, owns a `caffeinate` guard, and verifies PID plus creation time before cleanup.

The new YOLO stage wrapper uses the accepted Darwin parent-scoped `identity`, `child_identities`, `capture`, `alive` and `cleanup` primitives from the video supervisor. It has its own YOLO output path; it does not monkeypatch or bypass the video-specific `run_stage`, use symlink tricks or change the historical broad-PID YOLO runner. Discovery/identity/monitoring failures invalidate execution and trigger owned cleanup. Source changes, budget exhaustion, deadline expiration or incomplete endpoints do not become negative convergence findings.

## Preparation and verification

From the YOLO project, after implementation review and synthetic QA:

```sh
.venv/bin/python -B convergence_study.py prepare --output outputs/convergence-prepared-NEW
```

This writes the copied private dataset view, TRAIN/val-only data YAML, derivative 640/320 recipes, separate raw-source/view inventories, runtime/source hashes, an exact installed-distribution name/version map, `manifest.json` and `source-freeze.json`. It reads only permitted TRAIN/val artifacts and the original pretrained bytes for hashing; it loads no model. It creates no activation and starts no worker. Existing historical YAML/source/evidence are not replaced. A fresh prepared path is required.

Synthetic acceptance, using a fresh output path:

```sh
.venv/bin/python -B tests/e2e_convergence_study.py --output outputs/convergence-process-QA-NEW
.venv/bin/python -B tests/e2e_convergence_study.py --output outputs/convergence-tiny-QA-NEW --tiny-train
```

The first checks actual owned process completion, timeout, watcher/identity failures, forced cleanup, the five-GB disk reserve, immutable source/cap/deadline, production activation refusals, exact dataset membership and output-boundary refusals. The optional second additionally creates generated 64-pixel images and random, unpretrained YOLO11n weights; two real synthetic training epochs verify actual validator settings, full-precision same-pass evidence, numbered checkpoint timing and retained optimizer/float32 state. This is engineering QA, not a VisDrone result. No pretrained weights or actual dataset examples are used by tiny QA. Logs and a repeatable receipt remain under the project outputs directory.

After accepted QA, source/input/protocol freeze and a fresh activation under the existing current continuation authorization:

```sh
.venv/bin/python -B convergence_study.py run --prepared outputs/convergence-prepared-NEW --activation /absolute/path/to/new-reviewed-activation.json
```

The current “all time you need” instruction supplies the authority; old overnight windows and consumed video activations do not. The assistant-derived daytime-only limitation has been corrected after review. The prepared protocol does not authorize launch. Preserve interrupted stages; do not resume or reset them. Source or protocol edits require a new reviewed preparation before any later activation. All actual validation counts/settings, full histories, numbered artifacts and file hashes must pass cached endpoint verification before a stage can contribute a complete family result. The cached comparison performs no model calls. No new final-scoring command is part of this study.
