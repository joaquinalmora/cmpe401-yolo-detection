"""Cached report acceptance: known endpoint changes, complete evidence and no model imports."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    prepared = output / 'synthetic-stage'
    prepared.mkdir()
    settings = dict(max_det=902, conf=.001, iou=.7, split='val')
    controls = {}
    for resolution, initial, final, seconds in [('640', .2, .3, 4.), ('320', .1, .15, 2.)]:
        stage = prepared / resolution
        stage.mkdir()
        history, training = [], []
        for epoch in range(1, 41):
            value = initial if epoch <= 20 else final
            metrics = {'metrics/precision(B)': .5, 'metrics/recall(B)': .4,
                       'metrics/mAP50(B)': value, 'metrics/mAP50-95(B)': value, 'fitness': value}
            history.append(dict(epoch=epoch, **settings, full_precision_metrics=metrics,
                                per_class_ap=[[value]*10 for _ in range(10)], ap_class_index=list(range(10)),
                                seen_images=548, validation_losses={key: 1/epoch for key in ['box_loss', 'cls_loss', 'dfl_loss']}))
            training.append(dict(epoch=epoch, learning_rates={'lr/pg0': .001/epoch},
                                 train_losses={key: 1/epoch for key in ['train/box_loss', 'train/cls_loss', 'train/dfl_loss']},
                                 actual_settings=settings))
        save(stage / 'config.json', dict(synthetic=True))
        save(stage / 'validation-history.json', history)
        for epoch in [20, 40]:
            save(stage / f'validation-{epoch:02}.json', history[epoch-1])
            (stage / f'endpoint-{epoch:02}.pt').write_bytes(b'synthetic non-model checkpoint')
            with (stage / f'validation-{epoch:02}.jsonl').open('w') as stream:
                for image in range(548):
                    stream.write(json.dumps(dict(image=f'fixture-{image:04}.jpg', predictions={}, target_boxes=[], target_classes=[])) + '\n')
        artifacts = {path.name: sha(path) for path in stage.iterdir() if path.name.startswith(('endpoint-', 'validation-'))}
        save(stage / 'result.json', dict(status='complete', synthetic_only=True, completed_epochs=40,
             endpoint_epochs=[20, 40], train_threads=2, effective_workers=0, train_images=6471, val_images=548,
             additional_validation_passes=0, test_dev_accessed=False, validation_history=history,
             epoch_history=training, artifact_sha256=artifacts))
        controls[resolution] = dict(status='complete', seconds=seconds, peak_tree_rss_bytes=1000000,
             cleanup=dict(clean=True, forced=False, remaining_pids=[], inspection_errors=[]), config_sha256=sha(stage / 'config.json'))
        save(stage / 'control.json', controls[resolution])
    save(prepared / 'view-inventory.json', dict(files=[dict(path=f'fixture-{i:04}.jpg') for i in range(548)]))
    save(prepared / 'manifest.json', dict(scope='yolo-trainval-forty-epoch-horizon-v1',
         source_sha256={}, input_sha256={str(prepared / 'view-inventory.json'): sha(prepared / 'view-inventory.json')},
         seconds_cap=72000, epochs=40, endpoints=[20, 40], setup_QA_debit_seconds=1800,
         report_reserve_seconds=900))
    save(prepared / 'source-freeze.json', dict(manifest_sha256=sha(prepared / 'manifest.json')))
    save(prepared / 'ending.json', dict(status='complete', test_dev_accessed=False, final_candidate_changed=False,
                                      charged_seconds=2706., stages=controls))
    (prepared / 'ledger').mkdir()
    save(prepared / 'ledger/state.json', dict(status='idle', active_stage=None, charged_seconds=2706.,
         receipts=[dict(seconds=value) for value in [1800., 4., 2., 900.]]))
    guard = output / 'guard'
    guard.mkdir()
    (guard / 'sitecustomize.py').write_text("import sys\nclass NoModel:\n def find_spec(self,name,*args):\n  if name.split('.')[0] in {'torch','ultralytics','tensorflow'}:raise RuntimeError('Model import forbidden in cached report')\nsys.meta_path.insert(0,NoModel())\n")
    command = [sys.executable, '-B', str(ROOT / 'report_convergence_study.py'),
               '--run', str(prepared), '--output', str(output / 'report'), '--synthetic']
    env = dict(os.environ, PYTHONPATH=str(guard), PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', MPLCONFIGDIR=str(output / 'mpl'))
    done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=90)
    (output / 'report.log').write_text(done.stdout + done.stderr)
    assert done.returncode == 0, done.stderr
    result = json.loads((output / 'report/results.json').read_text())
    assert abs(result['runs']['640']['delta_mAP50_95']-.1) < 1e-12
    assert abs(result['runs']['320']['delta_mAP50_95']-.05) < 1e-12
    assert abs(result['resolution_gap']['20']-.1) < 1e-12
    assert abs(result['resolution_gap']['40']-.15) < 1e-12
    assert result['synthetic'] is True and result['model_calls'] == 0
    for name in ['horizon-comparison.png', 'loss-histories.png']:
        assert (output / 'report' / name).stat().st_size > 500
    assert 'within' in (output / 'report/summary.md').read_text().lower()
    summary_before = (output / 'report/summary.md').read_bytes()
    repeated = subprocess.run(command, env=env, capture_output=True, text=True, timeout=20)
    assert repeated.returncode != 0 and (output / 'report/summary.md').read_bytes() == summary_before
    def refuses(name, extra=None):
        altered = list(command)
        altered[altered.index('--output')+1] = str(output / name)
        if extra == 'unlabelled':
            altered.remove('--synthetic')
        done = subprocess.run(altered, env=env, capture_output=True, text=True, timeout=20)
        assert done.returncode != 0 and not (output / name).exists(), done.stderr
    refuses('unlabelled', 'unlabelled')
    ending = prepared / 'ending.json'
    before = ending.read_bytes()
    changed = json.loads(before); changed['status'] = 'execution_incomplete'
    save(ending, changed); refuses('incomplete'); ending.write_bytes(before)
    evidence = prepared / '640/validation-40.json'
    before = evidence.read_bytes(); evidence.write_bytes(before+b' ')
    refuses('modified-evidence'); evidence.write_bytes(before)
    receipt = dict(status='passed', checks=['known fixed endpoint and gap arithmetic',
                    'complete real report process and two figures', 'model imports forbidden',
                    'overwrite refusal preserves report', 'synthetic evidence requires explicit label',
                    'incomplete study refused before output', 'changed endpoint artifact refused before output'], synthetic_only=True)
    save(output / 'receipt.json', receipt)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.output.resolve()), indent=2))
