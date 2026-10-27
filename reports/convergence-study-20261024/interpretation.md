# Interpretation and reproduction — October 24, 2026

Both prespecified fresh trajectories completed 40 epochs. Within the new forty-epoch schedule, 640-pixel validation mAP50–95 increased from 0.1499139865 at epoch 20 to 0.1622706088 at epoch 40 (+1.2357 percentage points); 320 increased from 0.0596134478 to 0.0662592433 (+0.6646 points). The resolution gap increased from 9.0301 to 9.6011 points. This supports retaining the resolution/information-loss explanation: extra optimization at 320 did not close the observed gap. It does not isolate resolution from every possible capacity, augmentation or optimization interaction.

The late histories flatten and fluctuate. The last five epoch AP ranges were 0.1620199–0.1624107 at 640 and 0.0660390–0.0663849 at 320. Descriptive peaks occurred at epochs 38 and 37, respectively; neither replaces the predetermined epoch-40 endpoint. The curves do not prove complete convergence or a performance ceiling. Train/validation loss gaps alone cannot diagnose fitting because augmentation and aggregation differ. Astra's independent review recommends stopping automatic fitting and completing the deliverables; time remaining alone is insufficient reason for more epochs or seeds.

The primary contrast is epoch 40 minus epoch 20 **within each new trajectory**. A forty-epoch learning-rate schedule differs from the historical twenty-epoch schedule from the beginning, so this is not an isolated historical extra-twenty-epoch effect. One seed and the same 548 repeatedly exposed validation images provide descriptive development evidence, not independent final improvement or statistical significance. These are ten-class converted-label Ultralytics metrics with max_det 902, confidence 0.001 and NMS IoU 0.7, not official VisDrone challenge metrics. The original epoch-20 final candidate remains byte-identical; test-dev remains closed. No best-epoch substitution or final rescoring follows this result.

## Verification and resources

[Independent reconstruction](independent-review.json) reproduced all four complete 10×10 AP arrays exactly from 1,848,282 saved predictions and 38,759 targets per endpoint, without checkpoint loading or new prediction. It checked 548-image membership, 238 source hashes, four input bindings, all 14,038 original files and all 14,038 independently copied dataset files, four checkpoint hashes and both complete histories. The [reconstruction source](independent_reconstruction.py) is retained for inspection; it requires this machine's ignored artifacts and recorded absolute paths. The original label caches have isolation/source evidence rather than a separate before/after cache hash.

Both workers ended cleanly and the ledger is idle. Full family charge is 63,659.532/72,000 seconds, including 1,800 seconds QA and 900 seconds reporting reserve. Worker times were 48,324.385 and 12,635.147 seconds; peak sampled RSS was 1.206 and 0.784 GB, below the 3 GB bound, with two numerical threads. [Main closure check](../convergence-closure-20261024.json) found all twelve recorded owned identities ended by PID and creation time; no signals were sent. This activation is consumed and must not be reset.

The new reporter's [seven process E2E checks](reporter-e2e.json) cover known endpoint arithmetic, complete figure/report generation, refusal to import model frameworks, overwrite preservation, explicit synthetic labeling, incomplete-run refusal and modified-artifact refusal. Both production PNGs were visually inspected. The frozen execution engine's earlier twenty process/tiny-training cases remain valid; its source was unchanged.

## Reproduce cached reporting

From the YOLO checkout, with its locked environment and the preserved local run, choose a new output name:

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 \
  .venv/bin/python -B report_convergence_study.py \
  --run outputs/convergence-isolated-main-20261023 \
  --output reports/convergence-study-NEW
```

The reporter validates recorded bindings, complete histories, endpoint artifacts and immutable ledger arithmetic, then creates figures and numeric summaries with zero model calls. It refuses an existing output directory. The independent raw-prediction check is separate. Source export includes this report, figures, verifier source and receipts; data, weights, raw predictions, ledgers and most operational outputs remain local and are deliberately omitted. A remote source clone cannot run this cached command without those assets. Fresh main-dependency installation/source acceptance has passed; complete scientific retraining remains unverified. Future independent training requires a new finite prospective protocol, source/input freeze and activation, rather than reusing this consumed run.

[Summary and figures](summary.md) · [All endpoint numbers](results.json) · [Reporter verification](verification.json) · [Prospective protocol, preserved unchanged](../../docs/convergence-study-20261023.md).
