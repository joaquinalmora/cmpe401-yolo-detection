"""Native video E2E, written before implementation.

Failures to catch: letterbox restoration drifts, same-class NMS is absent or
cross-class boxes are suppressed, decoded and displayed counts are confused,
headless mode claims display timing, a failure overwrites a receipt, playback
leaves work unbounded. Uses a generated black clip and known raw predictions.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timedelta, timezone

ROOT = Path(__file__).resolve().parents[1]


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    executable = output / 'yolo-video'
    commands = []

    def invoke(*command, success=True):
        commands.append(list(map(str, command)))
        proc = subprocess.run(list(map(str, command)), capture_output=True, text=True, timeout=30,
                              env=os.environ | {'CLANG_MODULE_CACHE_PATH': str(output / 'module-cache')})
        assert (proc.returncode == 0) == success, proc.stdout + proc.stderr
        return proc

    invoke('swiftc', ROOT / 'native/VideoDemo.swift', '-o', executable)
    clip = output / 'fixture.mp4'
    invoke('ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=black:s=320x180:r=12:d=1',
           '-vf', 'drawbox=x=0:y=0:w=iw:h=ih/2:color=red:t=fill', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', clip)
    report = output / 'headless.json'
    invoke(executable, '--video', clip, '--fixture', '--headless', '--report', report, '--seconds', '2', '--fps', '12')
    result = json.loads(report.read_text())
    assert result['status'] == 'complete' and result['prediction_mode'] == 'synthetic_fixture'
    assert result['decoded_frames'] == 12 and result['inferred_frames'] == 12
    assert result['rendered_frames'] == 0 and result['frame_to_overlay_p95_ms'] is None
    assert result['display_timing_verified'] is False and result['dropped_before_inference'] == 0
    assert len(result['frame_results']) == 12
    assert result['frame_results'][0]['frame_id'] == 1
    assert result['frame_results'][0]['source_timestamp_seconds'] == 0
    assert result['frame_results'][0]['detections'] == result['first_detections']
    assert result['frame_results'][-1]['frame_id'] == 12
    assert result['frame_results'][-1]['source_timestamp_seconds'] == 11 / 12
    assert result['first_detections'] == [
        {'class_id': 3, 'confidence': 0.9, 'box': [80, 45, 240, 135]},
        {'class_id': 4, 'confidence': 0.7, 'box': [80, 45, 240, 135]},
    ], result['first_detections']
    window_report = output / 'window.json'
    invoke(executable, '--video', clip, '--fixture', '--report', window_report, '--seconds', '2', '--fps', '12',
           '--capture', output / 'window.png')
    window = json.loads(window_report.read_text())
    assert window['rendered_frames'] > 0 and window['appkit_draw_timing_verified'] is True
    assert window['display_timing_verified'] is False
    assert window['frame_to_overlay_p95_ms'] > 0
    assert window['decoded_frames'] == window['inferred_frames'] + window['dropped_before_inference']
    assert (output / 'window.png').read_bytes().startswith(b'\x89PNG')
    from PIL import Image
    screenshot = Image.open(output / 'window.png').convert('RGB')
    assert screenshot.getpixel((100, 100))[0] > 200
    assert max(screenshot.getpixel((100, 500))) < 25
    report960 = output / 'fixture960.json'
    invoke(executable, '--video', clip, '--fixture', '--headless', '--report', report960, '--seconds', '2',
           '--fps', '12', '--fixture-input-size', '960')
    result960 = json.loads(report960.read_text())
    assert result960['first_detections'] == result['first_detections'] + [
        {'class_id': 6, 'confidence': 0.6, 'box': [0, 45, 40, 135]}]
    assert result960['model_input_size'] == 960
    slow_report = output / 'slow.json'
    invoke(executable, '--video', clip, '--fixture', '--report', slow_report, '--seconds', '3', '--fps', '12',
           '--fixture-delay-ms', '160')
    slow = json.loads(slow_report.read_text())
    assert slow['dropped_before_inference'] > 0
    assert slow['decoded_frames'] == slow['inferred_frames'] + slow['dropped_before_inference']
    assert slow['frame_to_overlay_p95_ms'] >= 160
    retained = report.read_bytes()
    invoke(executable, '--video', clip, '--fixture', '--headless', '--report', report, success=False)
    assert report.read_bytes() == retained
    invoke(executable, '--video', output / 'missing.mp4', '--fixture', '--headless',
           '--report', output / 'missing.json', success=False)
    wrapper_output = ROOT / 'outputs' / output.name
    deadline = (datetime.now(timezone.utc) + timedelta(minutes=3)).isoformat()
    invoke(sys.executable, '-B', ROOT / 'native_video.py', '--video', clip, '--fixture', '--headless',
           '--output', wrapper_output, '--seconds', '2', '--fps', '12', '--deadline', deadline)
    bounded = json.loads((wrapper_output / 'receipt.json').read_text())
    assert bounded['status'] == 'complete' and bounded['peak_rss_bytes'] < 3_000_000_000
    assert (wrapper_output / 'activation-consumed.json').exists()
    invoke(sys.executable, '-B', ROOT / 'native_video.py', '--video', clip, '--fixture', '--headless',
           '--output', wrapper_output, '--deadline', deadline, success=False)
    receipt = dict(status='passed', groups=7, generated_media=True, synthetic_predictions=True,
                   natural_video_used=False, coreml_prediction_verified=False, display_timing_verified=False,
                   commands=commands, result=result)
    (output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output.resolve())
