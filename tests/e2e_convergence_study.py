"""Process acceptance for prospective YOLO horizon study; no scientific data or weights."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'convergence_study.py'


def run(output, tiny_train=False):
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', VECLIB_MAXIMUM_THREADS='2',
               YOLO_AUTOINSTALL='false', YOLO_OFFLINE='true')
    checks = []
    outside = subprocess.run([sys.executable, '-B', str(SCRIPT), 'run', '--prepared', str(SCRIPT),
                              '--activation', str(output / 'nonexistent-activation.json')],
                             env=env, capture_output=True, text=True, timeout=10)
    assert outside.returncode != 0 and 'implementation outputs' in outside.stderr
    checks.append('outside_output_refused_before_input_access')
    view = subprocess.run([sys.executable, '-B', str(SCRIPT), 'view-fixture',
                           '--output', str(output / 'isolated-dataset-view')],
                          env=env, capture_output=True, text=True, timeout=20)
    (output / 'isolated-dataset-view.log').write_text(view.stdout + view.stderr)
    assert view.returncode == 0, view.stderr
    view_receipt = json.loads((output / 'isolated-dataset-view/view-receipt.json').read_text())
    assert view_receipt['original_caches_unchanged'] and view_receipt['view_caches_initially_absent']
    assert view_receipt['all_files_copied_not_linked'] and view_receipt['raw_view_bytes_equal']
    assert view_receipt['view_mutation_refused'] and view_receipt['original_files_unchanged']
    assert view_receipt['dataset_yaml_points_to_view']
    checks.append('copied_dataset_view_fresh_label_caches_and_post_view_mutation_refusal')
    for scenario in ['complete', 'timeout', 'watcher_error', 'identity_error',
                     'source_changed', 'cleanup_forced', 'disk', 'cap', 'deadline', 'replay',
                     'activation_expired', 'activation_cap', 'activation_replay',
                     'inventory_add_label', 'inventory_add_image', 'inventory_missing_label', 'inventory_symlink']:
        destination = output / scenario
        command = [sys.executable, '-B', str(SCRIPT), 'fixture', '--output', str(destination),
                   '--scenario', scenario]
        done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=25)
        (output / (scenario + '.log')).write_text(done.stdout + done.stderr)
        assert done.returncode == 0, scenario + ': ' + done.stderr
        receipt = json.loads((destination / 'fixture-receipt.json').read_text())
        assert receipt['synthetic_only'] and not receipt['real_models_loaded']
        assert receipt['test_dev_accessed'] is False
        assert receipt['owned_processes_ended']
        assert receipt['ledger_reconciled']
        if scenario == 'complete':
            assert receipt['status'] == 'complete'
        elif scenario in ['source_changed', 'cap', 'deadline', 'replay',
                           'activation_expired', 'activation_cap', 'activation_replay',
                           'inventory_add_label', 'inventory_add_image', 'inventory_missing_label', 'inventory_symlink']:
            assert receipt['status'] == 'refused_before_worker'
        else:
            assert receipt['status'] == 'execution_incomplete'
        if scenario == 'cleanup_forced':
            assert receipt['forced_cleanup']
        checks.append(scenario)
    if tiny_train:
        destination = output / 'tiny-training'
        done = subprocess.run([sys.executable, '-B', str(SCRIPT), 'tiny-train',
                               '--output', str(destination)], env=env,
                              capture_output=True, text=True, timeout=210)
        (output / 'tiny-training.log').write_text(done.stdout + done.stderr)
        assert done.returncode == 0, done.stderr + done.stdout
        receipt = json.loads((destination / 'stage/result.json').read_text())
        assert receipt['status'] == 'complete' and receipt['synthetic_only']
        assert receipt['pretrained_weights_loaded'] is False
        assert receipt['completed_epochs'] == 2
        assert receipt['endpoint_epochs'] == [1, 2]
        assert receipt['additional_validation_passes'] == 0
        assert receipt['train_threads'] == 2 and receipt['effective_workers'] == 0
        assert len(receipt['validation_history']) == 2
        for row in receipt['validation_history']:
            assert row['max_det'] == 902 and row['conf'] == .001 and row['iou'] == .7
            assert row['split'] == 'val' and row['full_precision_metrics']
        import torch
        for epoch in [1, 2]:
            path = destination / f'stage/endpoint-{epoch:02}.pt'
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)
            assert checkpoint['epoch'] == epoch - 1 and checkpoint['epoch_number'] == epoch
            assert checkpoint['optimizer']['state']
            assert all(value.dtype == torch.float32 for value in checkpoint['ema'].state_dict().values()
                       if value.is_floating_point())
            assert (destination / f'stage/validation-{epoch:02}.jsonl').is_file()
        checks.append('random_two_epoch_training_actual_validator_and_endpoint_retention')
    result = dict(status='passed', checks=checks, tiny_training_executed=tiny_train,
                  real_training_executed=False, final_scoring=False, test_dev_accessed=False)
    with (output / 'receipt.json').open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tiny-train', action='store_true')
    args = parser.parse_args()
    print(json.dumps(run(args.output.resolve(), args.tiny_train), indent=2))
