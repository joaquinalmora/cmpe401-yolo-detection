# One-time frozen final test-dev assessment

The command below has already executed once. **Do not rerun it or remove the durable claim.** All 1,610 images / 75,102 GT boxes were evaluated and raw predictions, plots and labels were saved; export of the final summary then failed because NumPy integer scalars were not JSON serializable. The original supervisor receipt remains `partial`, and the claim is retained. Cached-prediction recovery has now completed without another model pass: actual cap 461 gives mAP50 0.2214380061 and mAP50–95 0.1235011776; top-confidence cap-300 reconstruction gives mAP50 0.2178728567 and mAP50–95 0.1222627436. These recomputed values use rounded exported predictions and may differ from the original internal unrounded metrics; the original log reports only rounded 0.221 / 0.123. The original receipt stays partial and the claim stays retained.

Executed command:

```sh
.venv/bin/python -B score_final.py --output outputs/final-test-dev-640-20261015
```

This runs only YOLO11n 640, validation-selected best epoch 20, SHA256 `e597b7bb0ffb5f112b4fd5a1fcaeb21ccc8bc3496f6519dcd8ca23af465a38d1`. Its original training receipt is also fixed by SHA256. Frozen requested evaluation settings are split `test`, 640 pixels, batch 2, confidence 0.001, NMS IoU 0.7, max_det 300, CPU, two numerical threads. The 320 model remains a development comparison and is not automatically assessed on test-dev.

Preflight rejects a missing/mismatched checkpoint, altered receipt/settings, missing local data root, existing output, or an existing durable final claim. It imports no model library for these rejections. Before any test-dev content is opened, the evaluator writes `freeze.json`, then exclusively creates and fsyncs `outputs/final-test-dev.claim`. A worker failure retains the claim and partial evidence; there is no automatic retry or claim removal. Treat partial assessment as partial, not a clean unseen test split. The freeze and claim guard against accidental repeat scoring; deliberate filesystem removal could bypass them.

The worker verifies the original test-dev ZIP hash against the setup receipt, requires all 1,610 images and labels, compares every prepared image with its original ZIP content, regenerates converted labels from original archived annotations and verifies exact agreement, and checks 75,102 retained boxes. This integrity step does not tune or select the candidate. It uses a dedicated local YAML with only the frozen test data paths. Python network connections and automatic package installation are disabled. No training or optimizer updates occur.

An independent supervisor samples process-tree RSS every 0.2 seconds with a 3 GB cap and enforces 600 seconds for startup, integrity checks and evaluation together. Termination uses the owned process group with a two-second grace before forced kill. A transient memory spike or two-second stop grace can exceed the sampled bound slightly. The supervisor prints only a result receipt, never command lines. Worker logs remain local evidence.

Retained outputs include the freeze, integrity manifest with image/label hashes, original-resolution predictions (`evaluation/predictions.json` plus saved labels), confusion plots and partial supervisor receipt. The metrics/per-class/speed JSON export failed; independently supervised cached recovery evidence is retained in `outputs/final-test-dev-640-20261015/recovery`. Metrics are **Ultralytics converted-label FINAL test-dev metrics**, not official VisDrone challenge AP. Conversion omits ignored regions/others. The runtime validator changed the frozen requested max_det 300 to 461, differing from both training-time validation cap 902 and the official 500 limit. This is a protocol deviation, not a revised freeze; see the [runtime-cap erratum](../reports/metric-protocol-correction-2026-10-15.md). Record these caveats with every final score. Do not tune after looking at test-dev.

The exact executed evaluator is preserved at `outputs/final-test-dev-640-20261015/code-snapshot/score_final.py`; its SHA256 `ac90c4a1f7e5e9f73187f61fc5869c41971f1c14e50418a0e4c89c64fc880167` matches the original freeze. The working evaluator now converts NumPy scalars explicitly at the JSON export boundary. It also reasserts the frozen cap 300 in `on_val_batch_start`, after `init_metrics` has applied its automatic override and before batch postprocessing/NMS, and captures the actual resolved argument settings for export. The two-thread `on_val_start` callback remains. Installed validator source orders these operations at lines 233 (start), 241 (initialization), 244 (batch start), and 263 (postprocess). This repaired source has not been executed on final test-dev; only a fake-validator regression verified 461 → 300 and recorded settings. This correction does not change the original frozen source or receipt and does not authorize a second evaluation.

Guard-only verification, requiring no inference or test-dev reads:

```sh
.venv/bin/python -B tests/e2e_final_guards.py
```

The test exercises all public CLI rejection paths inside a temporary copied project, with a symlink to the valid frozen checkpoint and a copy of its training receipt. No guard case consults or changes the real claim or test data. A NumPy integer/float per-class summary fixture reproduces the export failure and verifies native numeric JSON after the correction. It leaves a repeatable `outputs/final-guards-*/e2e-receipt.json`. The initial RED run failed because the evaluator did not exist. Passing guards do not establish that the real inference finishes inside the resource cap.
