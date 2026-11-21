"""Apply the protocol's fixed descriptive endpoints after controller lock."""
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from edge_benchmark import sha

OUT = Path(__file__).resolve().parent
REPORT = ROOT / 'reports/native-video-20261117'


def percentile(values, fraction):
    return sorted(values)[math.ceil(len(values) * fraction) - 1] if values else None


def main():
    lock = json.loads((OUT / 'locked-results.json').read_text())
    assert lock['protocol_sha256'] == sha(REPORT / 'generated-640-960-protocol.md')
    assert lock['identities_sha256'] == sha(REPORT / 'generated-640-960-identities.json')
    rows = []
    for index, row in enumerate(lock['rows']):
        result = dict(run=index + 1, block=row['block'], resolution=row['resolution'], status=row['status'],
                      directory=row['directory'], scheduled_frames=120, deadline_ms=1000 / 12,
                      attained_deadlines=0, deadline_attainment_percent=0, unmeasured_reason=row.get('reason'))
        if row['status'] != 'complete':
            rows.append(result)
            continue
        directory = Path(row['directory'])
        assert row['playback_sha256'] == sha(directory / 'playback.json')
        assert row['receipt_sha256'] == sha(directory / 'receipt.json')
        playback = json.loads((directory / 'playback.json').read_text())
        resource = json.loads((directory / 'receipt.json').read_text())
        frames = playback['frame_results']
        pts = playback['playback_timestamp_to_draw_ms']
        enqueue = playback['frame_to_overlay_ms']
        assert len(frames) == playback['inferred_frames'] == playback['rendered_frames']
        assert playback['decoded_frames'] == playback['inferred_frames'] + playback['dropped_before_inference']
        assert len(set(frame['frame_id'] for frame in frames)) == len(frames)
        assert all(1 <= frame['frame_id'] <= 120 and frame['source_timestamp_seconds'] == (frame['frame_id'] - 1) / 12 for frame in frames)
        assert [frame['playback_timestamp_to_draw_ms'] for frame in frames] == pts
        assert [frame['enqueue_to_draw_ms'] for frame in frames] == enqueue
        hits = sum(math.isfinite(value) and value <= 1000 / 12 for value in pts)
        result |= dict(decoded_frames=playback['decoded_frames'], inferred_frames=playback['inferred_frames'],
                       draw_calls=playback['rendered_frames'], dropped_frames=playback['dropped_before_inference'],
                       scheduled_without_draw=120 - len(frames), attained_deadlines=hits,
                       deadline_attainment_percent=100 * hits / 120,
                       missed_scheduled_deadlines=120 - hits, completed_draw_latency_denominator=len(frames),
                       pts_to_draw_p50_ms=percentile(pts, .5), pts_to_draw_p95_ms=percentile(pts, .95),
                       enqueue_to_draw_p50_ms=percentile(enqueue, .5), enqueue_to_draw_p95_ms=percentile(enqueue, .95),
                       startup_to_first_prediction_seconds=playback['start_to_first_prediction_seconds'],
                       startup_to_first_nonempty_prediction_seconds=playback['start_to_first_detection_seconds'],
                       first_processed_frame_id=frames[0]['frame_id'] if frames else None,
                       last_processed_frame_id=frames[-1]['frame_id'] if frames else None,
                       peak_rss_bytes=resource['peak_rss_bytes'], native_elapsed_seconds=playback['elapsed_seconds'],
                       launcher_elapsed_seconds=resource['elapsed_seconds'],
                       physical_display_verified=playback['display_timing_verified'],
                       pause_after_seconds=row.get('pause_seconds'))
        rows.append(result)
    contrasts = []
    for block in [1, 2]:
        pair = [row for row in rows if row['block'] == block and row['status'] == 'complete']
        if len(pair) == 2:
            low, high = sorted(pair, key=lambda row: row['resolution'])
            contrasts.append(dict(block=block, direction='960 minus 640',
                                  attained_deadline_difference_pp=high['deadline_attainment_percent'] - low['deadline_attainment_percent'],
                                  pts_to_draw_p95_difference_ms=high['pts_to_draw_p95_ms'] - low['pts_to_draw_p95_ms'],
                                  dropped_frame_difference=high['dropped_frames'] - low['dropped_frames']))
    result = dict(status=lock['status'], locked_results_sha256=sha(OUT / 'locked-results.json'),
                  analysis_source_sha256=sha(__file__), rows=rows, within_block_contrasts=contrasts,
                  quality_measured=False, generated_media_only=True, physical_display_verified=False)
    (REPORT / 'generated-640-960-results.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
