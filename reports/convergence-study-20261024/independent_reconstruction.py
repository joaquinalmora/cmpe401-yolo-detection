"""Independent cached review: stdlib/NumPy only; no models or final-set access."""
import argparse
import collections
import csv
import datetime
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'outputs/convergence-isolated-main-20261023'
read = lambda p: json.loads(Path(p).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def close(actual, expected, tolerance=1e-12):
    assert math.isclose(actual, expected, rel_tol=0, abs_tol=tolerance), (actual, expected)


def inventory(value):
    root = Path(value['data_root'])
    assert value['counts'] == {'train': 6471, 'val': 548}
    assert value['test_dev_included'] is False
    assert len(value['files']) == 14038
    indexed = {}
    for row in value['files']:
        path = Path(row['path'])
        relative = path.relative_to(root)
        assert relative.parts[0] in ['images', 'labels'] and relative.parts[1] == row['split']
        assert row['split'] in ['train', 'val'] and len(relative.parts) == 3
        assert not path.is_symlink() and path.is_file()
        assert path.stat().st_size == row['bytes'] and digest(path) == row['sha256'], path
        assert str(relative) not in indexed
        indexed[str(relative)] = row
    for split, count in value['counts'].items():
        for kind in ['images', 'labels']:
            directory = root / kind / split
            actual = {str(p.relative_to(root)) for p in directory.iterdir()}
            expected = {p for p in indexed if p.startswith(f'{kind}/{split}/')}
            assert actual == expected and len(actual) == count
        assert {Path(p).stem for p in indexed if p.startswith(f'images/{split}/')} == {
            Path(p).stem for p in indexed if p.startswith(f'labels/{split}/')}
    return indexed


def raw_metrics(path, expected_images, label_root):
    """Reimplement frozen float32 IoU matching and 101-point interpolated AP."""
    thresholds = np.linspace(.5, .95, 10, dtype=np.float32)
    tps, confs, predictions, targets, seen = [], [], [], [], []
    max_detections = 0
    for line in path.open():
        row = json.loads(line)
        assert row['coordinate_scope'] == 'letterboxed evaluation-grid xyxy; same arrays used by validator'
        assert row['image'] in expected_images
        seen.append(row['image'])
        pred = row['predictions']
        assert set(pred) == {'bboxes', 'conf', 'cls', 'extra'}
        a = np.asarray(row['target_boxes'], dtype=np.float32).reshape(-1, 4)
        b = np.asarray(pred['bboxes'], dtype=np.float32).reshape(-1, 4)
        pc, tc = np.asarray(pred['cls'], dtype=np.float32), np.asarray(row['target_classes'], dtype=np.float32)
        confidence = np.asarray(pred['conf'], dtype=np.float32)
        assert len(b) == len(pc) == len(confidence) <= 902 and len(a) == len(tc)
        max_detections = max(max_detections, len(b))
        assert all(np.isfinite(v).all() for v in [a, b, pc, tc, confidence])
        assert all(np.isin(v, np.arange(10)).all() for v in [pc, tc])
        assert (confidence >= np.float32(.001)).all() and (confidence <= 1).all()
        assert (a[:, 2:] > a[:, :2]).all() and (b[:, 2:] > b[:, :2]).all()
        source_classes = [int(line.split()[0]) for line in (label_root / (Path(row['image']).stem + '.txt')).read_text().splitlines() if line.strip()]
        assert collections.Counter(source_classes) == collections.Counter(tc.tolist())
        correct = np.zeros((len(b), 10), dtype=bool)
        if len(a) and len(b):
            overlap = np.maximum(np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]), 0)
            intersection = overlap[:, :, 0] * overlap[:, :, 1]
            area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
            area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
            iou = intersection / (area_a[:, None] + area_b[None, :] - intersection + np.float32(1e-7))
            iou *= tc[:, None] == pc
            for column, threshold in enumerate(thresholds):
                matches = np.asarray(np.nonzero(iou >= threshold)).T
                if len(matches):
                    if len(matches) > 1:
                        matches = matches[iou[matches[:, 0], matches[:, 1]].argsort()[::-1]]
                        matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                        matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
                    correct[matches[:, 1], column] = True
        tps.append(correct); confs.append(confidence); predictions.append(pc); targets.append(tc)
    assert len(seen) == 548 and len(set(seen)) == 548 and set(seen) == expected_images
    tp, conf, pc, tc = map(np.concatenate, [tps, confs, predictions, targets])
    assert len(tc) == 38759
    order = np.argsort(-conf)
    tp, conf, pc = tp[order], conf[order], pc[order]
    classes, counts = np.unique(tc, return_counts=True)
    assert classes.tolist() == list(range(10))
    ap, precision_curve, recall_curve = np.zeros((10, 10)), np.zeros((10, 1000)), np.zeros((10, 1000))
    grid = np.linspace(0, 1, 1000)
    for c, count in zip(classes.astype(int), counts):
        selected = pc == c
        cumulative_tp = tp[selected].cumsum(0)
        cumulative_fp = (1 - tp[selected]).cumsum(0)
        recall = cumulative_tp / (count + 1e-16)
        precision = cumulative_tp / (cumulative_tp + cumulative_fp)
        precision_curve[c] = np.interp(-grid, -conf[selected], precision[:, 0], left=1)
        recall_curve[c] = np.interp(-grid, -conf[selected], recall[:, 0], left=0)
        for j in range(10):
            mr = np.concatenate(([0.], recall[:, j], [recall[-1, j]], [1.]))
            mp = np.concatenate(([1.], precision[:, j], [0.], [0.]))
            envelope = np.maximum.accumulate(mp[::-1])[::-1]
            x = np.linspace(0, 1, 101)
            ap[c, j] = np.trapezoid(np.interp(x, mr, envelope), x)
    f1 = 2 * precision_curve * recall_curve / (precision_curve + recall_curve + 1e-16)
    y = f1.mean(0)
    width = round(len(y) * .1 * 2) // 2 + 1
    padded = np.concatenate((np.ones(width // 2) * y[0], y, np.ones(width // 2) * y[-1]))
    best = np.convolve(padded, np.ones(width) / width, mode='valid').argmax()
    values = {'metrics/precision(B)': float(precision_curve[:, best].mean()),
              'metrics/recall(B)': float(recall_curve[:, best].mean()),
              'metrics/mAP50(B)': float(ap[:, 0].mean()), 'metrics/mAP50-95(B)': float(ap.mean()),
              'fitness': float(ap.mean())}
    return ap, values, {'images': len(seen), 'predictions': len(pc), 'targets': len(tc), 'max_predictions_per_image': max_detections}


def main():
    started = time.monotonic()
    started_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
    m, ending = read(RUN / 'manifest.json'), read(RUN / 'ending.json')
    assert ending['status'] == 'complete' and not ending['test_dev_accessed'] and not ending['final_candidate_changed']
    assert m['epochs'] == 40 and m['endpoints'] == [20, 40] and m['seconds_cap'] == 72000
    freeze = read(RUN / 'source-freeze.json')
    assert freeze['manifest_sha256'] == digest(RUN / 'manifest.json') and freeze['source_sha256'] == m['source_sha256']
    for kind in ['source_sha256', 'input_sha256']:
        for path, expected in m[kind].items():
            assert 'Confidential' not in Path(path).parts
            assert digest(path) == expected, path
    for package, version in m['versions'].items():
        assert importlib.metadata.version(package) == version
    source_inventory, view_inventory = read(RUN / 'inventory.json'), read(RUN / 'view-inventory.json')
    originals, copies = inventory(source_inventory), inventory(view_inventory)
    assert originals.keys() == copies.keys()
    for name, row in originals.items():
        other = copies[name]
        assert row['sha256'] == other['sha256'] and row['bytes'] == other['bytes']
        s, t = Path(row['path']).stat(), Path(other['path']).stat()
        assert (s.st_dev, s.st_ino) != (t.st_dev, t.st_ino)
    data = yaml.safe_load((RUN / 'data.yaml').read_text())
    assert set(data) == {'path', 'train', 'val', 'names'} and data['path'] == view_inventory['data_root']
    expected_images = {row['path'] for row in view_inventory['files'] if Path(row['path']).parent == RUN / 'dataset/images/val'}
    histories, endpoints, summaries, recipes = {}, {}, {}, {}
    activation = read(RUN / 'activation-consumed.json')
    assert activation['manifest_sha256'] == digest(RUN / 'manifest.json') and activation['authorized'] is True
    authorization = datetime.datetime.fromisoformat(activation['authorized_at']).timestamp()
    expiry = datetime.datetime.fromisoformat(activation['expires_at']).timestamp()
    for resolution in ['640', '320']:
        directory = RUN / resolution
        recipe = m['recipes'][resolution]
        assert digest(recipe['path']) == recipe['sha256']
        recipes[resolution] = yaml.safe_load(Path(recipe['path']).read_text())
        r, control, launch, cfg = (read(directory / name) for name in ['result.json', 'control.json', 'launch.json', 'config.json'])
        assert control == ending['stages'][resolution] and control['status'] == 'complete' and control['returncode'] == 0
        assert control['reason'] is None and control['error'] is None
        assert control['cleanup'] == {'clean': True, 'forced': False, 'remaining_pids': [], 'inspection_errors': []}
        assert control['peak_tree_rss_bytes'] < 3000000000 and control['seconds'] <= m['stage_seconds_cap'][resolution]
        assert authorization <= launch['worker_created'] < launch['worker_created'] + control['seconds'] <= expiry
        assert control['config_sha256'] == launch['config_sha256'] == digest(directory / 'config.json')
        assert cfg['manifest_sha256'] == digest(RUN / 'manifest.json') and cfg['activation_sha256'] == digest(RUN / 'activation-consumed.json')
        assert r['status'] == 'complete' and r['completed_epochs'] == 40 and r['endpoint_epochs'] == [20, 40]
        assert not r['synthetic_only'] and r['pretrained_weights_loaded'] and not r['test_dev_accessed'] and r['additional_validation_passes'] == 0
        assert (r['train_threads'], r['requested_workers'], r['effective_workers'], r['train_images'], r['val_images']) == (2, 1, 0, 6471, 548)
        state = read(directory / 'worker-state.json')
        assert all(state[key] == r[key] for key in state)
        val, train = r['validation_history'], r['epoch_history']
        assert val == read(directory / 'validation-history.json') and len(val) == len(train) == 40
        csv_rows = list(csv.DictReader((directory / 'training/results.csv').open()))
        assert len(csv_rows) == 40
        for epoch, (v, t, row) in enumerate(zip(val, train, csv_rows), 1):
            assert v['epoch'] == t['epoch'] == int(row['epoch']) == epoch and v['seen_images'] == 548
            expected = {'max_det': 902, 'conf': .001, 'iou': .7, 'split': 'val'}
            assert all(v[k] == z for k, z in expected.items()) and t['actual_settings'] == expected
            assert all(math.isfinite(z) for group in [v['full_precision_metrics'], v['validation_losses'], t['train_losses'], t['learning_rates']] for z in group.values())
            ap = np.asarray(v['per_class_ap'])
            assert ap.shape == (10, 10) and v['ap_class_index'] == list(range(10)) and ((0 <= ap) & (ap <= 1)).all()
            close(float(ap.mean()), v['full_precision_metrics']['metrics/mAP50-95(B)'])
            close(float(ap[:, 0].mean()), v['full_precision_metrics']['metrics/mAP50(B)'])
            for key, value in t['learning_rates'].items():
                close(float(row[key]), value, 1e-7)
            for key, value in t['train_losses'].items():
                close(float(row[key]), value, 1e-4)
            for key, value in v['full_precision_metrics'].items():
                if key != 'fitness': close(float(row[key]), value, 1e-5)
        histories[resolution] = val
        expected_artifacts = {'validation-history.json'}
        for epoch in [20, 40]:
            expected_artifacts.update([f'endpoint-{epoch}.pt', f'validation-{epoch}.json', f'validation-{epoch}.jsonl'])
        assert set(r['artifact_sha256']) == expected_artifacts
        for name, expected in r['artifact_sha256'].items():
            assert digest(directory / name) == expected
        for epoch in [20, 40]:
            saved = read(directory / f'validation-{epoch}.json')
            assert saved == val[epoch - 1]
            computed_ap, metrics, counts = raw_metrics(directory / f'validation-{epoch}.jsonl', expected_images, RUN / 'dataset/labels/val')
            error = float(np.max(np.abs(computed_ap - np.asarray(saved['per_class_ap']))))
            assert error <= 1e-12, (resolution, epoch, error)
            for key, value in metrics.items(): close(value, saved['full_precision_metrics'][key])
            endpoints[f'{resolution}/{epoch}'] = {**metrics, **counts, 'max_ap_array_abs_difference': error}
        ap_values = [v['full_precision_metrics']['metrics/mAP50-95(B)'] for v in val]
        delta = ap_values[39] - ap_values[19]
        close(delta, ending['cached_endpoint_verification'][resolution]['primary_mAP50_95_difference'])
        summaries[resolution] = {'epoch20': ap_values[19], 'epoch40': ap_values[39], 'change': delta,
                                'historical_peak_epoch_not_selected': int(np.argmax(ap_values)) + 1,
                                'history_peak': max(ap_values), 'epoch35_to40_change_descriptive': ap_values[39] - ap_values[34],
                                'last_five_range_descriptive': [min(ap_values[-5:]), max(ap_values[-5:])],
                                'worker_seconds': control['seconds'], 'peak_rss_bytes': control['peak_tree_rss_bytes']}
    assert recipes['640'].keys() == recipes['320'].keys()
    different = {k for k in recipes['640'] if recipes['640'][k] != recipes['320'][k]}
    assert different <= {'imgsz', 'name'}
    original_candidate = read(ROOT / 'outputs/overnight-640-20261014/receipt.json')['checkpoints']['best.pt']
    assert digest(original_candidate['path']) == original_candidate['sha256']
    ledger = read(RUN / 'ledger/state.json')
    assert ledger['status'] == 'idle' and ledger['active_stage'] is None
    assert ledger['plan_sha256'] == digest(RUN / 'ledger/plan.json')
    close(sum(q['seconds'] for q in ledger['receipts']), ledger['charged_seconds'])
    close(1800 + 900 + sum(q['seconds'] for q in ending['stages'].values()), ending['charged_seconds'])
    assert ledger['charged_seconds'] == ending['charged_seconds'] <= 72000
    result = {'status': 'independently_verified', 'started_at': started_at, 'elapsed_seconds': time.monotonic() - started,
              'numerical_thread_environment': {k: os.environ.get(k) for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']},
              'source_hashes': len(m['source_sha256']), 'input_hashes': len(m['input_sha256']),
              'raw_source_files_hashed': len(originals), 'independent_view_files_hashed': len(copies),
              'original_pretrained_sha256': m['original_pretrained_sha256'], 'original_final_candidate_sha256_unchanged': original_candidate['sha256'],
              'four_endpoint_checkpoint_hashes_verified': True, 'endpoint_reconstruction': endpoints, 'trajectory_summaries': summaries,
              'resolution_gap_epoch20': summaries['640']['epoch20'] - summaries['320']['epoch20'],
              'resolution_gap_epoch40': summaries['640']['epoch40'] - summaries['320']['epoch40'],
              'charged_seconds': ending['charged_seconds'], 'manifest_sha256': digest(RUN / 'manifest.json'),
              'ending_sha256': digest(RUN / 'ending.json'), 'review_source_sha256': digest(__file__),
              'model_calls': 0, 'training_calls': 0, 'test_dev_accessed': False,
              'limitations': ['Checkpoint bytes verified without deserialization or new forwards.',
                             'Process cleanup is verified from receipts; live identity verification belongs to main.',
                             'Original raw image/label bytes and independent copies checked; original label-cache preservation has source/isolation evidence, not a separately retained before/after cache hash.',
                             'Single-seed development observations; late-history summaries are descriptive, with no endpoint reselection.',
                             'Elapsed time measures this complete cached reconstruction; earlier source review and a 1.709-second raw-AP probe were not included.']}
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('review.json'))
    args = parser.parse_args()
    with args.output.open('x') as stream: json.dump(result, stream, indent=2); stream.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
