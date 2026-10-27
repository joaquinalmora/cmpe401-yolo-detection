# Retained precision/recall operating point

The inspected local Ultralytics 8.4.163 `utils/metrics.py` selects `smooth(f1_curve.mean(0), 0.1).argmax()` at line 885, then reads per-class precision/recall at that common index on line 886. Standard aggregate P/R therefore summarize the maximum smoothed mean-F1 operating point; `conf=0.001` controls candidate filtering, not a statement that those P/R values were measured at confidence 0.001. The fixed-confidence 0.25 error diagnostics use a different operating point and matching protocol.

This is an inspection of the retained installed source; no inference or scoring was run. Installed source identity is recorded separately. Requested/resolved max_det remains distinct: training validation 902, final pass 461, frozen requested cap 300. Both final reconstructions remain approximate converted-label metrics.
