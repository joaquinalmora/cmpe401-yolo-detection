"""Verify and plot the frozen forty-epoch study from saved endpoints; no model calls."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

os.environ.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
from convergence_study import ROOT, SCOPE, bindings, load, verify_endpoints

AP = 'metrics/mAP50-95(B)'


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def collect(prepared, synthetic=False):
    if not prepared.is_relative_to(ROOT / 'outputs') or 'Confidential' in prepared.parts:
        raise ValueError('Use the permitted implementation study output')
    manifest, ending = load(prepared / 'manifest.json'), load(prepared / 'ending.json')
    if (manifest['scope'] != SCOPE or manifest['epochs'] != 40 or manifest['endpoints'] != [20, 40]
            or ending['status'] != 'complete' or ending['test_dev_accessed'] is not False
            or ending['final_candidate_changed'] is not False):
        raise ValueError('Completed fixed TRAIN/validation study with final closure required')
    if load(prepared / 'source-freeze.json')['manifest_sha256'] != digest(prepared / 'manifest.json'):
        raise ValueError('Frozen manifest binding differs')
    bound = {**manifest['source_sha256'], **manifest['input_sha256']}
    if any('Confidential' in Path(path).parts for path in bound):
        raise ValueError('Restricted binding refused')
    bindings(bound)
    view = load(prepared / 'view-inventory.json')
    if synthetic:
        images = [row['path'] for row in view['files']]
    else:
        directory = Path(view['data_root']) / 'images/val'
        images = [row['path'] for row in view['files'] if Path(row['path']).parent == directory]
    runs, raw, checks = {}, {}, {}
    stage_seconds = 0.
    for resolution in ['640', '320']:
        stage = prepared / resolution
        control = load(stage / 'control.json')
        if (control != ending['stages'][resolution] or control['status'] != 'complete'
                or not control['cleanup']['clean'] or control['cleanup']['forced']
                or control['cleanup']['remaining_pids'] or control['cleanup']['inspection_errors']
                or control['peak_tree_rss_bytes'] > 3000000000
                or control['config_sha256'] != digest(stage / 'config.json')):
            raise ValueError('Complete resource-valid clean stage required')
        stage_seconds += control['seconds']
        checks[resolution] = verify_endpoints(stage, 40, [20, 40], 6471, images, synthetic)
        raw[resolution] = result = load(stage / 'result.json')
        history = result['validation_history']
        for epoch in [20, 40]:
            row = history[epoch-1]
            values = row['per_class_ap']
            if not values or any(len(ap) != 10 or not all(math.isfinite(x) and 0 <= x <= 1 for x in ap) for ap in values):
                raise ValueError('Finite per-class AP evidence required')
            mean = sum(sum(ap) for ap in values)/(10*len(values))
            ap50 = sum(ap[0] for ap in values)/len(values)
            if not (math.isclose(mean, row['full_precision_metrics'][AP], abs_tol=1e-12)
                    and math.isclose(ap50, row['full_precision_metrics']['metrics/mAP50(B)'], abs_tol=1e-12)):
                raise ValueError('Per-class AP does not reconstruct endpoint metrics')
        first, last = (history[epoch-1]['full_precision_metrics'] for epoch in [20, 40])
        peak = max(history, key=lambda row: (row['full_precision_metrics'][AP], -row['epoch']))
        runs[resolution] = dict(epoch20=first, epoch40=last, delta_mAP50_95=last[AP]-first[AP],
             delta_mAP50=last['metrics/mAP50(B)']-first['metrics/mAP50(B)'],
             descriptive_peak_epoch=peak['epoch'], descriptive_peak_mAP50_95=peak['full_precision_metrics'][AP],
             worker_seconds=control['seconds'], peak_sampled_tree_rss_bytes=control['peak_tree_rss_bytes'])
    ledger = load(prepared / 'ledger/state.json')
    charged = sum(row['seconds'] for row in ledger['receipts'])
    if (ledger['status'] != 'idle' or ledger['active_stage'] is not None
            or abs(charged-ledger['charged_seconds']) > 1e-6
            or abs(charged-ending['charged_seconds']) > 1e-6 or charged > manifest['seconds_cap']
            or charged+1e-6 < stage_seconds+manifest['setup_QA_debit_seconds']+manifest['report_reserve_seconds']):
        raise ValueError('Closed immutable ledger accounting differs')
    return dict(status='verified_complete', synthetic=synthetic, runs=runs,
                resolution_gap={str(epoch): runs['640'][f'epoch{epoch}'][AP]-runs['320'][f'epoch{epoch}'][AP] for epoch in [20, 40]},
                charged_seconds=charged, cap_seconds=manifest['seconds_cap'], model_calls=0,
                test_dev_accessed=False, final_candidate_changed=False,
                cached_checks=checks, scope='within each new forty-epoch trajectory; single-seed development evidence'), raw


def report(prepared, output, synthetic=False):
    if output.exists() or not (output.is_relative_to(ROOT / 'reports') or output.is_relative_to(ROOT / 'outputs')):
        raise ValueError('Fresh implementation report output required')
    result, raw = collect(prepared, synthetic)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output.mkdir(parents=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    colors = {'640': '#245d86', '320': '#a7512d'}
    for resolution, records in raw.items():
        epochs = [row['epoch'] for row in records['validation_history']]
        axes[0].plot(epochs, [100*row['full_precision_metrics'][AP] for row in records['validation_history']],
                     label=resolution+' pixels', color=colors[resolution])
        axes[1].plot([20, 40], [100*result['runs'][resolution][f'epoch{epoch}'][AP] for epoch in [20, 40]],
                     marker='o', label=resolution+' pixels', color=colors[resolution])
    axes[0].set(xlabel='Epoch within the new 40-epoch schedule', ylabel='Validation mAP50–95 (%)', title='Complete validation histories')
    axes[1].set(xlabel='Predetermined endpoint', ylabel='Validation mAP50–95 (%)', title='Fixed endpoints; no best-epoch selection', xticks=[20, 40])
    for axis in axes:
        axis.grid(alpha=.2); axis.legend()
    for extension in ['png', 'svg']:
        fig.savefig(output / ('horizon-comparison.'+extension), dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(3, 2, figsize=(10, 8), layout='constrained')
    for column, resolution in enumerate(['640', '320']):
        records = raw[resolution]
        epochs = list(range(1, 41))
        for row, component in enumerate(['box', 'cls', 'dfl']):
            axis = axes[row, column]
            axis.plot(epochs, [item['train_losses'][f'train/{component}_loss'] for item in records['epoch_history']], label='Train')
            axis.plot(epochs, [item['validation_losses'][f'{component}_loss'] for item in records['validation_history']], label='Validation')
            axis.set(title=f'{resolution} pixels — {component}', xlabel='Epoch', ylabel='Recorded loss')
            axis.grid(alpha=.2); axis.legend()
    for extension in ['png', 'svg']:
        fig.savefig(output / ('loss-histories.'+extension), dpi=150)
    plt.close(fig)
    save(output / 'results.json', result)
    save(output / 'verification.json', dict(status='passed', model_calls=0,
         source_and_input_bindings_verified=True, complete_endpoint_and_ledger_checks=True,
         evidence_sha256={str(path): digest(path) for path in [prepared/'manifest.json', prepared/'ending.json', prepared/'ledger/state.json', prepared/'640/result.json', prepared/'320/result.json']},
         reporter_sha256=digest(__file__), figure_sha256={path.name: digest(path) for path in output.iterdir() if path.suffix in ['.png', '.svg']}))
    lines=['# Forty-epoch training-horizon comparison — October 24, 2026', '',
           '**Complete fixed study; no new final assessment.** '+('This report is synthetic acceptance evidence. ' if synthetic else '')+
           'Both fresh trajectories completed 40 epochs. The primary contrasts compare epochs 20 and 40 within each new schedule; the forty-epoch learning-rate schedule differs from the historical twenty-epoch recipe from the beginning.', '',
           '| Resolution | Epoch 20 mAP50–95 | Epoch 40 mAP50–95 | Change (percentage points) | Worker hours |',
           '| --- | ---: | ---: | ---: | ---: |']
    for resolution, values in result['runs'].items():
        lines.append(f"|{resolution}|{values['epoch20'][AP]:.8f}|{values['epoch40'][AP]:.8f}|{100*values['delta_mAP50_95']:+.4f}|{values['worker_seconds']/3600:.4f}|")
    lines += ['', '![Fixed endpoints and histories](horizon-comparison.png)', '',
              f"The 640−320 resolution gap is {100*result['resolution_gap']['20']:.4f} percentage points at epoch 20 and {100*result['resolution_gap']['40']:.4f} at epoch 40. These are descriptive, single-seed TRAIN/validation results on the same 548 exposed validation images; they establish neither significance nor independent final improvement. No endpoint is selected after observing the curves.", '',
              '![All recorded train and validation losses](loss-histories.png)', '',
              'Train losses reflect augmentation and recorded training aggregation; validation losses use a different data distribution. Their absolute gap alone does not diagnose underfitting or overfitting. Original learning-rate histories and every epoch metric remain in the retained result files.', '',
              f"Full family charge is {result['charged_seconds']:.3f}/{result['cap_seconds']} seconds, including conservative QA and reporting reserve. Peak sampled RSS is {result['runs']['640']['peak_sampled_tree_rss_bytes']/1e9:.3f}/{result['runs']['320']['peak_sampled_tree_rss_bytes']/1e9:.3f} GB at 640/320. Both stages ended cleanly and the ledger is idle. No activation, resource cap, source pool or final closure was reset.", '',
              'Raw same-pass endpoint predictions/targets, full-precision AP arrays, all 40-epoch histories and numbered full-float checkpoints remain local. Cached verification reconstructs fixed endpoint metrics, per-class AP means, image membership, artifact hashes and resource arithmetic with zero model calls. An independent raw-prediction reconstruction is reported separately.', '',
              'This is not a pure historical extra 20-epoch effect, a seed-robust result, official VisDrone challenge AP, or proof of convergence. The original final candidate remains unchanged, test-dev remains closed, and no extra inference was performed for reporting. Do not automatically add epochs, a new seed or an architecture grid.', '',
              '[Verification](verification.json) · [All endpoint metrics](results.json) · [Frozen protocol](../../docs/convergence-study-20261023.md).']
    (output / 'summary.md').write_text('\n'.join(lines)+'\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--synthetic', action='store_true', help='Explicitly label synthetic process-acceptance evidence')
    args = parser.parse_args()
    print(json.dumps(report(args.run.resolve(), args.output.resolve(), args.synthetic), indent=2))
