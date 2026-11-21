"""Hand-scored CLI regression: gaps, held results, exact-time arrivals and a stale overlay."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
positions = [100, 110, 120, 130]
scene = {
    "fps": 2,
    "regions": {"road": [40, 195, 920, 400]},
    "frames": [[[x, 200, x + 12, 210]] for x in positions],
}
# A cropped vehicle outside the scoring region has a matching prediction on both results.
for truths in scene["frames"]:
    truths.append([0, 200, 8, 210])
trace = {"frame_results": []}
for idx in (0, 2):
    trace["frame_results"].append({
        "frame_id": idx + 1, "source_timestamp_seconds": idx / 2,
        "playback_timestamp_to_draw_ms": 500,
        "detections": [
            {"class_id": 4, "confidence": 0.9, "box": scene["frames"][idx][0]},
            {"class_id": 3, "confidence": 0.8, "box": scene["frames"][idx][1]},
            {"class_id": 0, "confidence": 0.7, "box": [50, 200, 55, 205]},
        ],
    })
with tempfile.TemporaryDirectory() as temp:
    base = Path(temp)
    for name, data in [("scene", scene), ("trace", trace)]:
        (base / f"{name}.json").write_text(json.dumps(data))
    output = subprocess.check_output([
        sys.executable, str(HERE / "evaluate.py"), "--scene", str(base / "scene.json"),
        "--trace", str(base / "trace.json"),
    ], text=True)
modes = json.loads(output)["runs"][0]["modes"]
for name, expected in {
    "source_pts": (2, 2, 2, 0, 0.5),
    "measured_draw": (0, 3, 4, 1, 0.0),
    "draw_plus_1s": (0, 1, 4, 3, 0.0),
}.items():
    region = modes[name]["regions"]["road"]
    actual = (region["tp"], region["fp"], region["fn"], modes[name]["blank_ticks"],
              region["iou_per_truth"])
    assert actual == expected, (name, actual, expected)
print("PASS: hand-scored counts, classes, cropped edge, blanks, held results, exact arrival.")
