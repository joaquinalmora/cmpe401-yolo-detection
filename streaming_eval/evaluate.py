"""Replay archived detector results on an advancing video timeline."""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARCHIVE = ROOT / "reports/native-video-20261117"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clip_box(box, frame_size):
    width, height = frame_size
    x1, y1, x2, y2 = box
    left, top = max(0, x1), max(0, y1)
    right, bottom = min(width, x2), min(height, y2)
    if left < right and top < bottom:
        return [left, top, right, bottom]


def clip_detections(detections, frame_size):
    if frame_size is None:
        return detections
    visible = []
    for detection in detections:
        box = clip_box(detection["box"], frame_size)
        if box is not None:
            visible.append({**detection, "box": box})
    return visible


def iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection)


def inside(box, region):
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return region[0] <= x < region[2] and region[1] <= y < region[3]


def update_counts(counts, regions, truth, detections):
    unmatched = set(range(len(truth)))
    for pred in sorted(detections, key=lambda d: -d["confidence"]):
        if pred["class_id"] not in (3, 4):
            continue
        box = pred["box"]
        overlap, index = max(((iou(box, truth[i]), -i) for i in unmatched), default=(0, 0))
        if overlap >= 0.5:
            index = -index
            unmatched.remove(index)
            for name, area in regions.items():
                if inside(truth[index], area):
                    counts[name]["tp"] += 1
                    counts[name]["iou_sum"] += overlap
        else:
            for name, area in regions.items():
                if inside(box, area):
                    counts[name]["fp"] += 1
    for i in unmatched:
        for name, area in regions.items():
            if inside(truth[i], area):
                counts[name]["fn"] += 1


def summarize(counts):
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    denominator = 2 * tp + fp + fn
    return {"tp": tp, "fp": fp, "fn": fn,
            "f1": round(2 * tp / denominator, 6) if denominator else None,
            "iou_per_truth": round(counts["iou_sum"] / (tp + fn), 6) if tp + fn else None}


def projected_velocities(pts, detections, available):
    history = [(time, boxes) for time, boxes in available if 0.25 <= pts - time <= 0.75]
    if not history:
        return {}
    past_pts, past = min(history, key=lambda item: (abs(pts - item[0] - 0.5), -item[0]))
    candidates = {i for i, d in enumerate(past) if d["class_id"] in (3, 4)}
    velocities = {}
    for index, detection in sorted(enumerate(detections), key=lambda pair: -pair[1]["confidence"]):
        if detection["class_id"] not in (3, 4):
            continue
        box = detection["box"]
        overlap, neg_idx = max(((iou(box, past[j]["box"]), -j) for j in candidates), default=(0, 0))
        if overlap >= 0.1:
            match = -neg_idx
            candidates.remove(match)
            old = past[match]["box"]
            velocities[index] = [(box[k] + box[k + 2] - old[k] - old[k + 2]) / (2 * (pts - past_pts))
                                 for k in (0, 1)]
    return velocities


def translate(detections, velocities, age):
    projected = []
    horizon = min(age, 1.25)
    for i, detection in enumerate(detections):
        if i in velocities:
            vx, vy = velocities[i]
            box = [coord + velocity * horizon
                   for coord, velocity in zip(detection["box"], [vx, vy, vx, vy])]
            detection = {**detection, "box": box}
        projected.append(detection)
    return projected


def evaluate_mode(scene, records, mode, timeline=None):
    use_motion = mode.endswith("_projected")
    mode = mode.removesuffix("_projected")
    frame_size = scene.get("frame_size")
    events = []
    for row in records:
        pts = row["source_timestamp_seconds"]
        ready = pts if mode == "source_pts" else pts + row["playback_timestamp_to_draw_ms"] / 1000
        if mode == "draw_plus_1s":
            ready += 1
        events.append((ready, pts, clip_detections(row["detections"], frame_size)))
    ids = {row["source_timestamp_seconds"]: row["frame_id"] for row in records}
    events.sort(key=lambda event: event[:2])
    counts = {name: {"tp": 0, "fp": 0, "fn": 0, "iou_sum": 0.0} for name in scene["regions"]}
    ages, available, velocities = [], [], {}
    cursor, latest_pts, visible = 0, None, []
    for frame, truth in enumerate(scene["frames"]):
        now = frame / scene["fps"]
        while cursor < len(events) and events[cursor][0] <= now:
            _, pts, detections = events[cursor]
            if latest_pts is None or pts > latest_pts:
                latest_pts, visible = pts, detections
                if use_motion:
                    velocities = projected_velocities(pts, detections, available)
            available.append((pts, detections))
            cursor += 1
        displayed = visible
        if latest_pts is not None:
            age = now - latest_pts
            ages.append(age * 1000)
            if use_motion:
                displayed = clip_detections(translate(visible, velocities, age), frame_size)
        if frame_size is not None:
            truth = [box for original in truth if (box := clip_box(original, frame_size)) is not None]
        if timeline is not None:
            timeline.append({"source_id": ids.get(latest_pts), "detections": displayed})
        update_counts(counts, scene["regions"], truth, displayed)
    return {"blank_ticks": len(scene["frames"]) - len(ages),
            "median_held_age_ms": round(statistics.median(ages), 3) if ages else None,
            "p95_held_age_ms": round(sorted(ages)[math.ceil(0.95 * len(ages)) - 1], 3) if ages else None,
            "regions": {key: summarize(value) for key, value in counts.items()}}


def read_archive(path, size, identities):
    trace = json.loads(path.read_text())
    checks = {"status": "complete", "prediction_mode": "coreml_cpu_and_neural_engine",
              "appkit_draw_timing_verified": True, "video": identities["clip"]["path"],
              "model": identities[f"model{size}"]["path"], "model_input_size": size,
              "decode_fps": 12, "decoded_frames": 120, "confidence": 0.25, "nms_iou": 0.7}
    for key, expected in checks.items():
        if trace[key] != expected:
            raise ValueError(f"{path.name}: unexpected {key}")
    rows = trace["frame_results"]
    ids = [r["frame_id"] for r in rows]
    if ids != sorted(set(ids)) or ids != trace["inferred_frame_ids"] or len(ids) != trace["rendered_frames"]:
        raise ValueError(f"{path.name}: inconsistent frame IDs")
    for r in rows:
        frame = r["frame_id"] - 1
        age = r["playback_timestamp_to_draw_ms"]
        if not (0 <= frame < 120 and r["source_timestamp_seconds"] == frame / 12 and age >= 0):
            raise ValueError(f"{path.name}: inconsistent timing on frame {frame + 1}")
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, help="JSON annotations with fps, frames and regions")
    parser.add_argument("--trace", type=Path, help="Native-format trace to use with --scene")
    parser.add_argument("--dump-fixture", action="store_true", help="Emit generated geometry only")
    args = parser.parse_args()
    if bool(args.scene) != bool(args.trace) or (args.scene and args.dump_fixture):
        parser.error("supply --scene and --trace together, or use the built-in fixture")
    if args.scene:
        scene = json.loads(args.scene.read_text())
        traces = [(args.trace, json.loads(args.trace.read_text()))]
        provenance = {"scene_sha256": digest(args.scene)}
    else:
        from fixture import GENERATOR_SHA256, build_scene
        if digest(ROOT / "native/generate_traffic.py") != GENERATOR_SHA256:
            raise ValueError("Fixture generator changed; verify the geometry adapter first.")
        scene = build_scene()
        if args.dump_fixture:
            print(json.dumps(scene))
            return
        identities = json.loads((ARCHIVE / "generated-640-960-identities.json").read_text())
        provenance = {"generator_sha256": GENERATOR_SHA256, "clip_sha256": identities["clip"]["sha256"]}
        traces = []
        for index, size in enumerate([640, 960, 960, 640], start=1):
            path = ARCHIVE / f"systems-run-{index}-playback.json"
            traces.append((path, read_archive(path, size, identities)))
    runs = []
    for path, trace in traces:
        modes = {mode: evaluate_mode(scene, trace["frame_results"], mode)
                 for mode in ["source_pts", "measured_draw", "draw_plus_1s",
                              "measured_draw_projected", "draw_plus_1s_projected"]}
        runs.append({"trace": path.name, "trace_sha256": digest(path),
                     "input_size": trace.get("model_input_size"), "inferred_frames": len(trace["frame_results"]),
                     "modes": modes})
    print(json.dumps({"fps": scene["fps"], "ticks": len(scene["frames"]), "provenance": provenance,
                      "runs": runs}, indent=2))


if __name__ == "__main__":
    main()
