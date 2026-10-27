"""Replot retained forty-epoch histories without local runs, data or models."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
COMPONENTS = ['box', 'cls', 'dfl']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_history(path):
    history = json.loads(path.read_text())
    if history['scope'] != 'yolo-retained-horizon-v1' or history['evidence'] not in ['recorded', 'synthetic']:
        raise ValueError('Versioned, explicitly labelled retained history required')
    if history['study'] != dict(epochs=40, endpoints=[20, 40], seed=401, validation_images=548,
                               final_candidate_changed=False, test_dev_accessed=False):
        raise ValueError('Fixed forty-epoch development study and final closure required')
    if set(history['runs']) != {'640', '320'} or set(history['source_result_sha256']) != {'640', '320'}:
        raise ValueError('Exactly one history and source hash per resolution required')
    for resolution, rows in history['runs'].items():
        if not re.fullmatch('[0-9a-f]{64}', history['source_result_sha256'][resolution]):
            raise ValueError('Original result SHA256 required')
        if [row['epoch'] for row in rows] != list(range(1, 41)):
            raise ValueError('Expected exactly ordered epochs one through forty')
        for row in rows:
            values = [row['map50_95'], row['map50']]
            if not all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1 for v in values):
                raise ValueError('Finite AP values in [0,1] required')
            for phase in ['train', 'validation']:
                if set(row[phase]) != set(COMPONENTS):
                    raise ValueError('All three recorded loss components required')
                if not all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in row[phase].values()):
                    raise ValueError('Finite nonnegative recorded losses required')
    return history


def report(source, output):
    source, output = source.resolve(), output.resolve()
    if 'Confidential' in source.parts or 'Confidential' in output.parts:
        raise ValueError('Confidential paths forbidden')
    if output.exists() or not any(output.is_relative_to(ROOT / name) for name in ['outputs', 'reports']):
        raise ValueError('Fresh project outputs or reports directory required')
    original_sha = digest(source)
    history = load_history(source)
    metrics = dict(evidence=history['evidence'], epochs_per_resolution=40, model_calls=0,
                   test_dev_accessed=False, final_candidate_changed=False, runs={})
    for resolution, rows in history['runs'].items():
        metrics['runs'][resolution] = dict(epoch20_mAP50_95=rows[19]['map50_95'],
            epoch40_mAP50_95=rows[39]['map50_95'], delta_mAP50_95=rows[39]['map50_95']-rows[19]['map50_95'],
            epoch20_mAP50=rows[19]['map50'], epoch40_mAP50=rows[39]['map50'],
            delta_mAP50=rows[39]['map50']-rows[19]['map50'])
    metrics['resolution_gap'] = {str(epoch): history['runs']['640'][epoch-1]['map50_95']-
                                history['runs']['320'][epoch-1]['map50_95'] for epoch in [20, 40]}
    output.mkdir(parents=True)
    os.environ.update(MPLCONFIGDIR=str(output/'mplconfig'), OMP_NUM_THREADS='2',
                      OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    label = 'Synthetic fixture' if history['evidence'] == 'synthetic' else 'Retained recorded histories'
    subtitle = label + ' — single-seed reused development; new 40-epoch schedules'
    colors = {'640': '#245d86', '320': '#a7512d'}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout='constrained')
    for resolution in ['640', '320']:
        rows = history['runs'][resolution]
        axes[0].plot([r['epoch'] for r in rows], [100*r['map50_95'] for r in rows],
                     color=colors[resolution], label=resolution+' pixels')
        axes[1].plot([20, 40], [100*rows[i-1]['map50_95'] for i in [20, 40]],
                     marker='o', color=colors[resolution], label=resolution+' pixels')
    axes[0].set(title='All retained validation epochs', xlabel='Epoch within new schedule', ylabel='Recorded mAP50–95 (%)')
    axes[1].set(title='Fixed endpoints; no best-epoch selection', xlabel='Predetermined epoch', ylabel='Recorded mAP50–95 (%)', xticks=[20, 40])
    for axis in axes:
        axis.grid(alpha=.2); axis.legend(frameon=False)
    fig.suptitle(subtitle, fontsize=11)
    for suffix in ['png', 'svg']:
        fig.savefig(output/('horizon-comparison.'+suffix), dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(3, 2, figsize=(10, 8.5), layout='constrained')
    for column, resolution in enumerate(['640', '320']):
        rows = history['runs'][resolution]
        for number, component in enumerate(COMPONENTS):
            axis = axes[number, column]
            for phase, title in [('train', 'Training'), ('validation', 'Validation')]:
                axis.plot([r['epoch'] for r in rows], [r[phase][component] for r in rows], label=title)
            axis.set(title=f'{resolution} pixels — {component}', xlabel='Epoch', ylabel='Recorded loss')
            axis.grid(alpha=.2); axis.legend(frameon=False)
    fig.suptitle(subtitle, fontsize=11)
    for suffix in ['png', 'svg']:
        fig.savefig(output/('loss-histories.'+suffix), dpi=160)
    plt.close(fig)
    if digest(source) != original_sha:
        raise ValueError('Retained history changed during plotting')
    if any(name in sys.modules for name in ['torch', 'tensorflow', 'ultralytics', 'convergence_study']):
        raise RuntimeError('Unexpected model/execution-source import')
    (output/'retained-history.json').write_bytes(source.read_bytes())
    (output/'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False)+'\n')
    lines = ['# Portable forty-epoch history reconstruction', '', subtitle+'.', '',
             'This is not a pure extra twenty-epoch effect: each new schedule differs from the historical twenty-epoch run from its start. Fixed endpoints only; no final candidate change or new test-dev access.', '',
             '| Resolution | Epoch 20 mAP50–95 | Epoch 40 mAP50–95 | Change (percentage points) |',
             '| --- | ---: | ---: | ---: |']
    for resolution, row in metrics['runs'].items():
        lines.append(f"| {resolution} | {row['epoch20_mAP50_95']:.8f} | {row['epoch40_mAP50_95']:.8f} | {100*row['delta_mAP50_95']:+.4f} |")
    lines += ['', '![Retained histories and fixed endpoints](horizon-comparison.png)', '',
              '![All train and validation loss components](loss-histories.png)', '',
              'Loss aggregation/augmentation differ between training and validation; their absolute gap alone does not diagnose fitting. These curves establish neither complete convergence nor seed-robust superiority. Metrics are converted-label Ultralytics development measurements, not official VisDrone challenge scores.', '',
              'The input retains eighty logged history rows and original result-file hashes. This regenerates figures and endpoint arithmetic, not predictions, AP matching, encoder tensors or historical resource verification. No data, labels, weights, models or ignored run files are opened. Unsigned hashes provide local integrity, not independent proof of provenance.']
    (output/'summary.md').write_text('\n'.join(lines)+'\n')
    receipt = dict(status='complete', evidence=history['evidence'], rows=80, model_calls=0,
                   source_history_sha256=original_sha, original_result_sha256=history['source_result_sha256'],
                   plotter_sha256=digest(Path(__file__)), figures={p.name:digest(p) for p in output.iterdir() if p.suffix in ['.png', '.svg']})
    (output/'receipt.json').write_text(json.dumps(receipt, indent=2, allow_nan=False)+'\n')
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(report(args.history, args.output), indent=2))
