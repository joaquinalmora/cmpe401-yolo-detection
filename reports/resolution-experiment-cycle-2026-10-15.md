# Controlled resolution experiment and improvement cycle

## Question and hypothesis

VisDrone aerial images contain many small objects: 26,586 of 38,759 validation GT boxes fall below 32² original pixels. Downsampling to 320 pixels can erase their spatial detail. Increasing input size to 640 should improve their recovery while increasing CPU cost. This is the theory behind the single controlled resolution experiment; the measured result supplies the justified improvement cycle required under Part III/IV.

## Controlled settings and execution

Both YOLO11n models trained on the same 6,471 images for 20 epochs, using the same pretrained weights, seed 401, batch 2 / nominal batch 2, AdamW policy, augmentation policy, two CPU numerical threads and 548-image validation split. The 640 run executed first, followed by 320; describing 320→640 as the improvement direction does not imply an invented historical order. Resolution and output paths were the only changed settings. Validation-selected checkpoints were epoch 20 at 640 and epoch 16 at 320. Test-dev played no role.

[Verified settings and checkpoint evidence](resolution-comparison-20261015-verification.json) · [640 receipt](../outputs/overnight-640-20261014/receipt.json) · [320 receipt](../outputs/overnight-320-20261014/receipt.json).

## Evaluation and conclusion

640 achieved Ultralytics validation mAP50–95 0.14850 versus 0.05669 at 320: a 9.181 percentage-point advantage. At the separately fixed diagnostic confidence 0.25 / matching IoU 0.5, small-object recall rose from 6.91% to 23.26%, and overall recall from 19.37% to 36.43%. Medium/large recall also improved. This supports the resolution hypothesis and justifies retaining 640 as the accuracy-oriented candidate.

The improvement costs compute. Full training took 5 h 58 min 56 s at 640 versus 1 h 48 min 4 s at 320 (3.32 times). Matched single-image median latency on the same frozen 32 validation images was 22.33 ms versus 8.12 ms (about 2.75 times). 320 remains a meaningful speed-oriented negative accuracy result, preserved alongside 640.

[Full results](results.md) · [Error analysis, per-class failures and annotated examples](validation-analysis-20261015.md).

## Freeze, limitations and optional work

Freeze YOLO11n 640 / epoch-20 best checkpoint for one final test-dev assessment, selected solely on validation mAP50–95. The frozen final request retained confidence 0.001, NMS IoU 0.7 and max_det 300, but the executed validator automatically changed the cap to 461. Both training-time validation runs used resolved cap 902. See the [runtime-cap correction](metric-protocol-correction-2026-10-15.md); the cap deviation must be disclosed without changing the freeze or rerunning test-dev. Diagnostic confidence 0.25 is not a new selection threshold.

Twenty epochs do not establish convergence: 640 peaks at its last epoch; 320 peaks at epoch 16 and ends slightly lower. A single seed does not establish statistical significance or isolate optimization from model capacity. Prepared labels omit ignored regions and others, so reported numbers are not official VisDrone challenge AP. The final test-dev model pass executed once. Summary export failed after inference; cached predictions were recovered without another model call, with approximate mAP50–95 0.1223 at predeclared cap 300 and 0.1235 at actual cap 461. Rounding and exported geometry prevent exact recovery. The original partial receipt and protocol deviation remain disclosed in the [final report](final-test-dev-2026-10-15.md).

This completed resolution experiment supports both the controlled experiment and its improvement-cycle discussion. Another multi-hour training run is not automatically required. Optional extensions include repeated seeds, longer training to study convergence, or targeted rare-class/small-object interventions; none is represented as completed or required here.

## Updated evidence links

[Training/validation loss histories](training-dynamics-2026-10-15.md) complete the required loss plots. [Final assessment and cached recovery](final-test-dev-2026-10-15.md) is documented. The final set is exposed; any subsequent validation experiment remains exploratory.
