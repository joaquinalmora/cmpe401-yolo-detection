"""Build a native side-by-side comparison from prior inference and a matching CFR video."""
import argparse
from contextlib import ExitStack
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(arguments):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New output folder")
    parser.add_argument("--extra-delay-ms", type=int, choices=[0, 1000], default=0)
    parser.add_argument("--preview", action="store_true", help="Present a timed Mac window in place of exporting")
    args = parser.parse_args(arguments)
    trace = json.loads(args.trace.read_text())
    if trace["prediction_mode"] != "coreml_cpu_and_neural_engine" or not trace["appkit_draw_timing_verified"]:
        parser.error("expected recorded native Core ML detections and per-frame draw ages")
    fps = trace["decode_fps"]
    probe = json.loads(subprocess.check_output([
        "ffprobe","-v","error","-select_streams","v:0","-show_entries",
        "stream=width,height,time_base:frame=best_effort_timestamp","-of","json", str(args.video),
    ]))
    stream = probe["streams"][0]
    base = Fraction(stream["time_base"])
    pts = [float(int(frame["best_effort_timestamp"])*base) for frame in probe["frames"]]
    if len(pts) != trace["decoded_frames"] or any(abs(t-i/fps) > 1e-7 for i,t in enumerate(pts)):
        parser.error("source must match the trace's original zero-based constant-rate presentation clock")
    # The archived course trace has a byte-identified input. Other callers supply the matching source video.
    video_sha = sha(args.video)
    if Path(trace["video"]).parent.name == "native-traffic-preview-20261117":
        identity_path = ROOT / "reports/native-video-20261117/generated-640-960-identities.json"
        if video_sha != json.loads(identity_path.read_text())["clip"]["sha256"]:
            parser.error("video does not match the registered source hash for this archive")
    source = ROOT/"native/ReplayComparison.swift"
    output = args.output
    output.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory() as temporary:
        temp = Path(temporary)
        swift = temp/"comparison"
        spec = temp/"spec.json"
        spec.write_text(json.dumps({"width":stream["width"], "height":stream["height"],
                                    "pts":pts, "delay":args.extra_delay_ms}))
        env = os.environ | {"CLANG_MODULE_CACHE_PATH": str(temp/"cache")}
        subprocess.run(["swiftc", str(source), "-o", str(swift)],check=True,env=env,timeout=120)
        # A fresh folder isolates the run; the completion receipt is written after the full pipeline.
        with ExitStack() as stack:
            decode = stack.enter_context(subprocess.Popen([
                "ffmpeg","-nostdin","-v","error","-threads","2","-i",str(args.video),"-map","0:v:0","-an",
                "-fps_mode","passthrough","-pix_fmt","bgra","-f","rawvideo","pipe:1"],stdout=subprocess.PIPE))
            command = [str(swift), str(args.trace), str(spec), str(output/"timeline.json")]
            if args.preview:
                command.append("--preview")
            native = stack.enter_context(subprocess.Popen(command,stdin=decode.stdout,
                                                          stdout=None if args.preview else subprocess.PIPE))
            decode.stdout.close()
            if not args.preview:
                movie = output/"comparison.mp4"
                encode = stack.enter_context(subprocess.Popen([
                    "ffmpeg","-nostdin","-v","error","-n","-f","rawvideo","-pix_fmt","bgra","-s","1280x420",
                    "-r",str(fps),"-i","pipe:0","-an","-c:v","libx264","-threads","2","-crf","17",
                    "-pix_fmt","yuv420p","-movflags","+faststart",str(movie)],stdin=native.stdout))
                native.stdout.close()
                if encode.wait(timeout=120):
                    raise RuntimeError("comparison movie encoding failed")
            if native.wait(timeout=120):
                raise RuntimeError("native overlay failed")
            if decode.wait(timeout=10) and not args.preview:
                raise RuntimeError("source decoding failed")
    ticks = json.loads((output/"timeline.json").read_text())
    receipt = {"mode":"window" if args.preview else "movie", "extra_delay_ms":args.extra_delay_ms,
               "frames_presented":len(ticks), "source_fps":fps, "trace_sha256":sha(args.trace),
               "video_sha256":video_sha,"swift_sha256":sha(source),"fresh_inference":False}
    if not args.preview:
        if len(ticks) != len(pts):
            raise ValueError("timeline failed to cover the source video")
        receipt["movie_sha256"] = sha(output/"comparison.mp4")
    (output/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt))
    return 0
