"""Fixed prospective controller. One failure closes the remaining schedule."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from edge_benchmark import dump, sha, tree_sha

OUT = Path(__file__).resolve().parent
REPORT = ROOT / 'reports/native-video-20261117'
IDENTITIES = json.loads((REPORT / 'generated-640-960-identities.json').read_text())
SCHEDULE = [(1, 640), (1, 960), (2, 960), (2, 640)]


def check_inputs():
    for value in IDENTITIES.values():
        assert tree_sha(Path(value['path']))[0] == value['sha256'], value['path']


def validate(path):
    result = json.loads(path.read_text())
    frames = result['frame_results']
    assert result['decoded_frames'] == result['inferred_frames'] + result['dropped_before_inference']
    assert result['inferred_frames'] == result['rendered_frames'] == len(frames)
    assert [f['frame_id'] for f in frames] == result['inferred_frame_ids']
    assert len(set(result['inferred_frame_ids'])) == len(frames)
    assert result['inferred_frame_ids'] == sorted(result['inferred_frame_ids'])
    assert all(1 <= f['frame_id'] <= 120 and f['source_timestamp_seconds'] == (f['frame_id'] - 1) / 12 for f in frames)
    assert [f['enqueue_to_draw_ms'] for f in frames] == result['frame_to_overlay_ms']
    assert [f['playback_timestamp_to_draw_ms'] for f in frames] == result['playback_timestamp_to_draw_ms']
    assert result['decode_fps'] == 12 and result['confidence'] == 0.25
    assert result['nms_iou'] == 0.7 and result['max_detections'] == 300
    assert result['prediction_mode'] == 'coreml_cpu_and_neural_engine'
    return result


def main():
    check_inputs()
    rows = [dict(block=block, resolution=size, status='unattempted', directory=str(ROOT / 'outputs' / ('native-systems-%d-%d-%d-20261117' % (index + 1, block, size)))) for index, (block, size) in enumerate(SCHEDULE)]
    for index, row in enumerate(rows):
        check_inputs()
        (OUT / 'phase').write_text('run-%d-%d' % (index + 1, row['resolution']))
        command = [str(ROOT / '.venv/bin/python'), '-B', str(ROOT / 'native_video.py'),
                   '--video', IDENTITIES['clip']['path'], '--model', IDENTITIES['model%d' % row['resolution']]['path'],
                   '--output', row['directory'], '--seconds', '12', '--fps', '12', '--confidence', '0.25',
                   '--deadline', (datetime.now(timezone.utc) + timedelta(seconds=180)).isoformat()]
        row['started'] = datetime.now(timezone.utc).isoformat()
        row['returncode'] = subprocess.call(command)
        directory = Path(row['directory'])
        row['status'] = 'failed'
        row['receipt_sha256'] = sha(directory / 'receipt.json') if (directory / 'receipt.json').exists() else None
        if row['returncode'] != 0:
            row['reason'] = 'launcher_failed'
            break
        try:
            result = validate(directory / 'playback.json')
            assert result['model_input_size'] == row['resolution']
            receipt = json.loads((directory / 'receipt.json').read_text())
            assert receipt['status'] == 'complete' and receipt['inputs_unchanged']
            row['playback_sha256'] = sha(directory / 'playback.json')
            row['status'] = 'complete'
        except (AssertionError, KeyError, ValueError, OSError) as error:
            row['reason'] = '%s: %s' % (type(error).__name__, error)
            break
        if index < len(rows) - 1:
            (OUT / 'phase').write_text('pause-after-%d' % (index + 1))
            before = time.monotonic()
            time.sleep(15)
            row['pause_seconds'] = time.monotonic() - before
    check_inputs()
    lock = dict(protocol_sha256=sha(REPORT / 'generated-640-960-protocol.md'),
                identities_sha256=sha(REPORT / 'generated-640-960-identities.json'),
                rows=rows, status='complete' if all(r['status'] == 'complete' for r in rows) else 'closed_after_failure')
    dump(OUT / 'locked-results.json', lock, exclusive=True)
    return 0 if lock['status'] == 'complete' else 1


if __name__ == '__main__':
    raise SystemExit(main())
