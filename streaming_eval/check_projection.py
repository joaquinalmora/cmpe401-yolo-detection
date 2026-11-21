"""A causal correction must infer direction from two observed boxes and leave warmup uncorrected."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
scene = {"fps": 4, "regions": {"road": [0, 0, 200, 200]}, "frames": []}
for x in [60, 65, 70, 75, 80, 85]:
    scene["frames"].append([[x, 50, x + 20, 60]])
trace = {"frame_results": []}
for idx in [0, 2]:
    trace["frame_results"].append({
        "frame_id": idx + 1, "source_timestamp_seconds": idx / 4, "playback_timestamp_to_draw_ms": 500,
        "detections": [{"class_id": 3, "confidence": 0.9, "box": scene["frames"][idx][0]}],
    })
with tempfile.TemporaryDirectory() as temp:
    base = Path(temp)
    for name, item in [("scene", scene), ("trace", trace)]:
        (base / name).write_text(json.dumps(item))
    result = json.loads(subprocess.check_output([
        sys.executable, str(HERE / "evaluate.py"), "--scene", str(base / "scene"),
        "--trace", str(base / "trace"),
    ]))
modes = result["runs"][0]["modes"]
assert modes["measured_draw"]["regions"]["road"]["tp"] == 0
projected = modes["measured_draw_projected"]
assert projected["blank_ticks"] == 2
assert projected["regions"]["road"] == {
    "tp": 2, "fp": 2, "fn": 4, "f1": 0.4, "iou_per_truth": 0.333333,
}
print("PASS: only two causally observed boxes recover the final two positions; warmup stays missed.")
