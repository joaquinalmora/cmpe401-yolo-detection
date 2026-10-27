"""Synthetic subprocess E2E; writes a repeatable receipt, never reads real caches."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'adaptive_resolution_pilot.py'

def write(p, value):
    p.write_text(json.dumps(value, allow_nan=True))

def main():
    destination = Path(sys.argv[1])
    destination.mkdir(parents=True, exist_ok=False)
    probe = """import runpy
m=runpy.run_path(__import__('sys').argv[1])
r={'gt_boxes':[[0,0,10,10],[20,20,120,120]],'gt_classes':[0,1], 'boxes':[[0,0,10,10],[0,0,10,10],[20,20,120,120]],'classes':[0,0,0],'scores':[.9,.8,.7]}
assert m['match'](r)==[1,1,1,0,2]
for name in ['torch','tensorflow','ultralytics']:
 try: __import__(name)
 except PermissionError: pass
 else: raise AssertionError(name)
"""
    subprocess.run([sys.executable,'-c',probe,str(SCRIPT)],check=True)
    checks = ['independent_known_matching_and_model_import_denial']
    with tempfile.TemporaryDirectory(prefix='adaptive fixture spaces ') as temporary:
        root = Path(temporary)
        rows = []
        identities = []
        for i in range(8):
            name = f'P{i}_1.jpg'
            label = root / f'{i}.txt'
            label.write_text('0 0.05 0.05 0.1 0.1\n')
            identities.append({'image': name, 'group': f'P{i}', 'label': str(label), 'image_sha256': hashlib.sha256(name.encode()).hexdigest(), 'label_sha256': hashlib.sha256(label.read_bytes()).hexdigest()})
            rows.append({'image': name, 'group': f'P{i}', 'width': 100, 'height': 100, 'gt_boxes': [[0,0,10,10]], 'gt_classes': [0], 'boxes': [[0,0,10,10]], 'classes': [0], 'scores': [.1], 'pipeline_repetitions_seconds': [1,1,1]})
        high = copy.deepcopy(rows)
        for r in high:
            r['scores'] = [.9]
            r['pipeline_repetitions_seconds'] = [2,2,2]
        config = {'images': identities, 'source_sha256': {str(__file__): hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}}
        write(root/'config.json', config)
        def reset():
            write(root/'full640.json', rows)
            write(root/'full960.json', high)
        def invoke(name, success):
            output = root/name
            process = subprocess.run([sys.executable, str(SCRIPT), '--cache-root', str(root), '--output', str(output), '--synthetic'], capture_output=True, text=True)
            assert (process.returncode == 0) == success, process.stderr
            assert output.exists() == success
            checks.append(name)
            return json.loads((output/'result.json').read_text()) if success else None
        reset()
        result = invoke('valid', True)
        assert result['baseline']['small_matched'] == 0 and result['full960']['small_matched'] == 8
        assert result['routes']['oracle']['small_matched'] == 2
        assert result['random_expectation']['small_gain'] == 2
        assert result['branch_status'] == 'stopped_oracle'
        assert 'fixed' not in result['routes']
        assert result['routes']['oracle']['estimated_additive_latency_ratio'] == 1.5
        assert len(result['routes']['oracle']['selected']) == 2
        assert result['model_inference_calls'] == 0
        concentrated = copy.deepcopy(high)
        for r in concentrated[2:]:
            r['scores'] = [.1]
        write(root/'full960.json',concentrated)
        concentrated_result = invoke('oracle passes fixed gate evaluated',True)
        assert len(concentrated_result['routes']['fixed']['selected']) == 2
        assert 'beat_random_expected_small_recall_by_2pp' in concentrated_result['converted_gates']
        assert concentrated_result['advance'] is False
        historical = root/'historical current source.py'
        historical.write_text('original source\n')
        historical_hash = hashlib.sha256(historical.read_bytes()).hexdigest()
        snapshot = root/'code-snapshot'/historical.name
        snapshot.parent.mkdir()
        snapshot.write_bytes(historical.read_bytes())
        snapshot_config = copy.deepcopy(config)
        snapshot_config['source_sha256'] = {str(historical):historical_hash}
        write(root/'source-snapshot.json',{str(historical):historical_hash})
        write(root/'config.json',snapshot_config)
        reset()
        historical.write_text('later changed source\n')
        restored = invoke('changed current exact historical snapshot',True)
        assert restored['historical_source_resolution'][str(historical)] == str(snapshot.resolve())
        historical.unlink()
        invoke('moved current exact historical snapshot',True)
        snapshot.write_text('corrupted snapshot\n')
        invoke('corrupt historical snapshot',False)
        snapshot.write_text('original source\n')
        write(root/'source-snapshot.json',{str(historical):'0'*64})
        invoke('mismatched snapshot receipt',False)
        write(root/'config.json',config)
        reset(); write(root/'full960.json', high[:-1]); invoke('missing pair', False)
        reset(); bad=copy.deepcopy(high);bad[0]['scores']=[float('nan')];write(root/'full960.json',bad);invoke('nonfinite',False)
        reset();bad=copy.deepcopy(high);bad[0]['gt_classes']=[1];write(root/'full960.json',bad);invoke('GT mismatch',False)
        reset();bad=copy.deepcopy(config);bad['images'][0]['image_sha256']='bad';write(root/'config.json',bad);invoke('bad source identity',False)
        write(root/'config.json',config);reset();bad=copy.deepcopy(config);bad['source_sha256'][str(__file__)]='0'*64;write(root/'config.json',bad);invoke('changed source',False)
    write(destination/'e2e-receipt.json', {'passed':True,'checks':checks,'script_sha256':hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),'test_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})

if __name__ == '__main__':
    main()
