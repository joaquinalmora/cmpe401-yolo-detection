"""A left-boundary crossing exercises projected IoU, FP region centers and fully hidden boxes."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
scene = {
    "fps": 2, "frame_size": [100, 100],
    "regions": {"full": [0, 0, 100, 100], "edge": [0, 0, 4, 100]},
    "frames": [[[15, 10, 35, 20]], [[5, 10, 25, 20]], [[0, 10, 15, 20]], [[0, 10, 5, 20]], []],
}
trace = {"frame_results": []}
for idx, left in enumerate([15, 5]):
    trace["frame_results"].append({
        "frame_id": idx + 1, "source_timestamp_seconds": idx / 2, "playback_timestamp_to_draw_ms": 0,
        "detections": [{"class_id": 3, "confidence": 0.9, "box": [left, y, left + 20, y + 10]}
                       for y in [10, 80]],
    })
with tempfile.TemporaryDirectory() as temp:
    base = Path(temp)
    for name, item in [("scene", scene), ("trace", trace)]:
        (base / name).write_text(json.dumps(item))
    result = json.loads(subprocess.check_output([
        sys.executable, str(HERE / "evaluate.py"), "--scene", str(base / "scene"),
        "--trace", str(base / "trace"),
    ]))
regions = result["runs"][0]["modes"]["measured_draw_projected"]["regions"]
for name, visible in [("full", 4), ("edge", 1)]:
    expected = {"tp": visible, "fp": visible, "fn": 0, "f1": 0.666667, "iou_per_truth": 1.0}
    assert regions[name] == expected, (name, regions[name], expected)
print("PASS: cropped boxes match visible truth; false positives use visible centers; invisible boxes drop.")
