"""Verify every Swift replay tick against Python ground truth and decode its MP4."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess
import sys

import evaluate
from fixture import build_scene

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path, help="Output of native_video.py compare")
parser.add_argument("--trace", type=Path, default=evaluate.ARCHIVE / "systems-run-1-playback.json")
args = parser.parse_args()
report = json.loads((args.directory / "receipt.json").read_text())
assert report["trace_sha256"] == evaluate.digest(args.trace)
trace = json.loads(args.trace.read_text())
scene = build_scene()
timeline = args.directory / "timeline.json"
ticks = json.loads(timeline.read_bytes() if timeline.exists() else gzip.decompress(timeline.with_suffix(".json.gz").read_bytes()))
assert len(ticks) == len(scene["frames"]) == 120
mode = {0: "measured_draw", 1000: "draw_plus_1s"}[report["extra_delay_ms"]]
for variant in ("held", "projected"):
    expected = []
    native_mode = mode if variant == "held" else mode + "_projected"
    expected_metrics = evaluate.evaluate_mode(scene, trace["frame_results"], native_mode, timeline=expected)
    counts = {name: {"tp": 0, "fp": 0, "fn": 0, "iou_sum": 0.0} for name in scene["regions"]}
    for i, (tick, reference) in enumerate(zip(ticks, expected, strict=True)):
        assert abs(tick["pts"] - i / 12) < 1e-8
        assert tick.get("source_id") == reference["source_id"], i
        boxes = tick[variant]
        expected_boxes = [d for d in reference["detections"] if d["class_id"] in (3, 4)]
        assert len(boxes) == len(expected_boxes), i
        for obs, ref in zip(boxes, expected_boxes):
            assert obs["class_id"] == ref["class_id"] and obs["confidence"] == ref["confidence"]
            assert max(abs(a-b) for a,b in zip(obs["box"], ref["box"])) < 1e-7, i
        evaluate.update_counts(counts, scene["regions"], scene["frames"][i], boxes)
    assert {k: evaluate.summarize(v) for k,v in counts.items()} == expected_metrics["regions"]
movie = args.directory / "comparison.mp4"
assert evaluate.digest(movie) == report["movie_sha256"]
probe = json.loads(subprocess.check_output([
    "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
    "-show_entries", "stream=nb_read_frames,r_frame_rate,width,height,duration", "-of", "json", str(movie),
]))["streams"][0]
assert (probe["nb_read_frames"], probe["r_frame_rate"], float(probe["duration"])) == ("120","12/1",10.0)
assert (probe["width"],probe["height"]) == (1280,420)
# Read frame 49. The same video appears in both panes with distinct native overlay colors.
from PIL import Image
raw = subprocess.check_output(["ffmpeg", "-v", "error", "-ss", "4", "-i", str(movie),
                              "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
image = Image.frombytes("RGB", (1280,420), raw)
counts = [0,0]
for dx in (0,640):
    for red,green,blue in image.crop((dx,60,dx+640,420)).convert("RGB").get_flattened_data():
        if dx == 0 and red > 195 and 90 < green < 205 and blue < 75:
            counts[0] += 1
        if dx and green > 160 and blue > 160 and red < 90:
            counts[1] += 1
assert min(counts) > 100, counts
print(f"PASS: {len(ticks)} PTS, source IDs, held/projected coordinates and regional metrics; "
      f"120-frame movie with verified overlays ({counts}).")
