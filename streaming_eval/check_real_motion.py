"""Two seconds of 1 m/s motion have hand-calculable held and projected error."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile

with tempfile.TemporaryDirectory() as temp:
    path = Path(temp) / "track.csv"
    with path.open("w") as f:
        w = csv.writer(f)
        w.writerow(["frame_nr","time","measurement_available","state1","state2"])
        for i in range(51):
            w.writerow([i,i/25,int(i != 16),i/25,0])
    output = subprocess.check_output([sys.executable, str(Path(__file__).with_name("real_motion.py")),
                                      "--single-track", str(path)])
report = json.loads(output)["pooled"]
for delay, error, ticks in [("80ms",0.08,34),("1000ms",1,13)]:
    row = report[delay]["all"]
    assert (row["ticks"],row["held_median_m"],row["projected_p95_m"]) == (ticks,error,0)
    assert report[delay]["stopped"]["ticks"] == report[delay]["turning"]["ticks"] == 0
print("PASS: exact 80 ms/1 s errors, support exclusions, empty strata.")
