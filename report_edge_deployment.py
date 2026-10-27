"""Report an edge-deployment run: table of every row, JSON rows, and a latency/accuracy figure.

Reads only the runner's results.json; no model, image or label is opened. Rows that did not
complete stay in the table with their status and are never plotted.
"""
import argparse
import json
from pathlib import Path

RESOURCE = {'T32': '2-thread CPU', 'O32': '2-thread CPU', 'T32-mt': 'unrestricted CPU',
            'C16-cpu': 'Core ML-managed CPU', 'C16-ne': 'accelerator-assisted', 'C8-ne': 'accelerator-assisted'}
LABEL = {'T32': 'PyTorch FP32 (2 thr)', 'T32-mt': 'PyTorch FP32 (default thr)', 'O32': 'ONNX Runtime FP32 (2 thr)',
         'C16-cpu': 'Core ML FP16, CPU only', 'C16-ne': 'Core ML FP16, CPU+NE', 'C8-ne': 'Core ML 8-bit palettized, CPU+NE'}
ORDER = list(LABEL)
# Validated categorical slots 1-6 (light surface); contrast WARN is relieved by direct labels and the table.
COLOR = dict(zip(ORDER, ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300']))
MARKER = {'T32': 'o', 'T32-mt': 'o', 'O32': 's', 'C16-cpu': '^', 'C16-ne': '^', 'C8-ne': '^'}


def rows_of(results):
    rows = []
    for row in results['rows']:
        if row['mode'] != 'full':
            continue
        complete = row['status'] == 'complete'
        agreement = row.get('raw_agreement') or {}
        rows.append(dict(resolution=row['resolution'], configuration=row['configuration'], status=row['status'],
                         resource=RESOURCE[row['configuration']], label=LABEL[row['configuration']],
                         map50_95=row['validation']['map50_95'] if complete else None,
                         map50=row['validation']['map50'] if complete else None,
                         median_ms=row['latency']['median_ms'] if complete else None,
                         p90_ms=row['latency']['p90_ms'] if complete else None,
                         inference_ms=row['latency']['inference_median_ms'] if complete else None,
                         load_seconds=row['latency']['load_seconds'] if complete else None,
                         first_predict_seconds=row['latency']['first_predict_seconds'] if complete else None,
                         peak_rss_mb=row['peak_rss_bytes'] / 1e6 if row.get('peak_rss_bytes') else None,
                         artifact_mb=row['artifact']['bytes'] / 1e6 if complete and 'artifact' in row else None,
                         max_box_abs_px=agreement.get('max_box_abs_px'), p99_box_abs_px=agreement.get('p99_box_abs_px'),
                         max_box_abs_px_confident=agreement.get('max_box_abs_px_confident'),
                         max_score_abs=agreement.get('max_score_abs'), faithful=row.get('faithful'),
                         neural_engine_ops=(row.get('backend', {}).get('compute_plan') or {}).get(
                             'preferred_device_counts', {}).get('MLNeuralEngineComputeDevice'),
                         plotted=complete))
    return rows


def number(value, digits):
    return '—' if value is None else ('%.' + str(digits) + 'f') % value


def table(rows, results):
    lines = ['| Res | Config | Backend | Resource class | Status | mAP50-95 | Δ vs T32 | Median ms | p90 ms | Inference ms | '
             'Construct s | First predict s | Peak RSS MB | Artifact MB | Raw box p99 px (all anchors) | '
             'Raw box max px (kept anchors) | Raw score max | Faithful |',
             '|' + ' --- |' * 18]
    for row in rows:
        reference = next((r for r in rows if r['resolution'] == row['resolution'] and r['configuration'] == 'T32'
                          and r['map50_95'] is not None), None)
        delta = row['map50_95'] - reference['map50_95'] if reference and row['map50_95'] is not None else None
        faithful = {True: 'faithful', False: 'not faithful', None: '—'}[row['faithful']]
        lines.append('| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (
            row['resolution'], row['configuration'], row['label'], row['resource'], row['status'],
            number(row['map50_95'], 5), number(delta, 5), number(row['median_ms'], 2), number(row['p90_ms'], 2),
            number(row['inference_ms'], 2), number(row['load_seconds'], 2), number(row['first_predict_seconds'], 2),
            number(row['peak_rss_mb'], 0), number(row['artifact_mb'], 1), number(row['p99_box_abs_px'], 4),
            number(row['max_box_abs_px_confident'], 4), number(row['max_score_abs'], 6), faithful))
    gate = results.get('gate')
    head = ['# Edge deployment results', '', 'Run status: **%s**. Ultralytics validation metrics on converted labels; '
            'single run on one machine. Resource classes differ, so only 2-thread CPU rows are equal-resource comparisons.' % results['status']]
    if gate:
        head.append('Setup gate (historical settings, 640): %s, mAP50-95 %s vs expected %s (tolerance %g).' % (
            'passed' if gate['passed'] else 'FAILED', number(gate.get('validation', {}).get('map50_95'), 10),
            gate['expected'], gate['tolerance']))
    notes = ['', 'Construct s: model object creation. Exported formats load lazily, so their first predict includes loading '
             'and Core ML compilation. Kept anchors: anchors whose reference (T32) class score is at least 0.25, '
             'the predict confidence threshold. The all-anchor columns include low-confidence anchors that NMS discards.']
    return '\n'.join(head + [''] + lines + notes) + '\n'


def figure(rows, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    resolutions = sorted({r['resolution'] for r in rows}, key=int, reverse=True)
    fig, axes = plt.subplots(1, len(resolutions), figsize=(6.5 * len(resolutions), 5.2), squeeze=False, sharey=True)
    relative = {}
    for resolution in resolutions:
        reference = next((r for r in rows if r['resolution'] == resolution and r['configuration'] == 'T32' and r['plotted']), None)
        for r in rows:
            if r['resolution'] == resolution and r['plotted'] and reference and reference['map50_95'] > 0:
                relative[id(r)] = 100 * r['map50_95'] / reference['map50_95']
    for axis, resolution in zip(axes[0], resolutions):
        points = [r for r in rows if r['resolution'] == resolution and id(r) in relative]
        for r in points:
            axis.scatter(r['median_ms'], relative[id(r)], s=64, color=COLOR[r['configuration']],
                         marker=MARKER[r['configuration']], edgecolors='#fcfcfb', linewidths=2, zorder=3)
            below = r['configuration'] in ('T32-mt', 'C8-ne')  # neighbours of T32 and C16-ne; label underneath
            axis.annotate(r['configuration'], (r['median_ms'], relative[id(r)]), textcoords='offset points',
                          xytext=(4, -14) if below else (7, 5), fontsize=9, color='#2b2b29')
        axis.set_title('%s px input' % resolution, fontsize=11, color='#2b2b29', loc='left')
        axis.set_xlabel('Median end-to-end latency per image (ms)', color='#5d5d58')
        axis.set_ylabel('mAP50-95 relative to PyTorch FP32 at this size (%)', color='#5d5d58')
        axis.grid(color='#e6e5df', linewidth=0.8)
        axis.set_axisbelow(True)
        for side in ['top', 'right']:
            axis.spines[side].set_visible(False)
        for side in ['left', 'bottom']:
            axis.spines[side].set_color('#c3c2b7')
        axis.tick_params(colors='#5d5d58')
        axis.set_xlim(left=0)
        if relative:
            low = min(relative.values())
            axis.set_ylim(min(98.0, low - 0.3), 100.4)
        if not points:
            axis.text(0.5, 0.5, 'no completed rows', transform=axis.transAxes, ha='center', color='#5d5d58')
    handles = [plt.Line2D([], [], marker=MARKER[c], linestyle='', color=COLOR[c], markersize=8,
                          label='%s: %s (%s)' % (c, LABEL[c], RESOURCE[c])) for c in ORDER]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=8.5)
    fig.suptitle('YOLO11n deployment formats on Apple M4: latency vs accuracy (absolute mAP in the table)', x=0.01,
                 ha='left', fontsize=12, color='#2b2b29')
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    fig.savefig(path, dpi=160, facecolor='#fcfcfb')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    results = json.loads(Path(args.results).read_text())
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    rows = rows_of(results)
    (output / 'rows.json').write_text(json.dumps(rows, indent=1) + '\n')
    (output / 'summary.md').write_text(table(rows, results))
    figure(rows, output / 'pareto.png')
    print(json.dumps(dict(status='reported', rows=len(rows), output=str(output))))


if __name__ == '__main__':
    main()
