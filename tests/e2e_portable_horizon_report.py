"""Portable horizon CLI process proof: plots/arithmetic, isolation and refusals.

Failure cases: omitted/reordered epochs, nonfinite or impossible metrics, existing
outputs, history mutation, ignored-asset dependency and accidental model imports.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    isolated = output / 'source copy with spaces'
    isolated.mkdir()
    history = dict(scope='yolo-retained-horizon-v1', evidence='synthetic',
                   study=dict(epochs=40, endpoints=[20, 40], seed=401, validation_images=548,
                              final_candidate_changed=False, test_dev_accessed=False),
                   source_result_sha256={'640': 'a'*64, '320': 'b'*64}, runs={})
    for resolution, scale in [('640', .01), ('320', .005)]:
        history['runs'][resolution] = [dict(epoch=epoch, map50_95=epoch*scale,
            map50=epoch*scale+.1, train={key: 2/epoch for key in ['box','cls','dfl']},
            validation={key: 3/epoch for key in ['box','cls','dfl']}) for epoch in range(1,41)]
    source = isolated/'history.json'
    source.write_text(json.dumps(history, allow_nan=False)+'\n')
    guard = isolated/'sitecustomize.py'
    guard.write_text("import sys\nclass DenyModels:\n def find_spec(self, fullname, path=None, target=None):\n  if fullname.split('.')[0] in {'torch','tensorflow','ultralytics','convergence_study','report_convergence_study'}: raise RuntimeError('Forbidden model/source import: '+fullname)\nsys.meta_path.insert(0,DenyModels())\n")
    cli = isolated/'plot_retained_horizon.py'
    if (ROOT/'plot_retained_horizon.py').exists():
        shutil.copyfile(ROOT/'plot_retained_horizon.py', cli)
    checks=[]

    def command(name, input_path, destination, success=True):
        process=subprocess.run([sys.executable,'-B',str(cli),'--history',str(input_path),
            '--output',str(destination)],capture_output=True,text=True,timeout=60,
            env=os.environ|{'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(isolated),
                'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','MKL_NUM_THREADS':'2'})
        (output/(name+'.log')).write_text(process.stdout+process.stderr)
        if (process.returncode==0)!=success:
            (output/'receipt.json').write_text(json.dumps(dict(status='failed',case=name,
                returncode=process.returncode,completed=checks,model_calls=0),indent=2)+'\n')
            raise AssertionError(process.stdout+process.stderr)

    destination=isolated/'outputs/plots'
    command('portable',source,destination)
    metrics=json.loads((destination/'metrics.json').read_text())
    assert metrics['evidence']=='synthetic' and metrics['model_calls']==0
    assert metrics['epochs_per_resolution']==40
    assert math.isclose(metrics['runs']['640']['delta_mAP50_95'],.2,abs_tol=1e-12)
    assert math.isclose(metrics['runs']['320']['delta_mAP50_95'],.1,abs_tol=1e-12)
    assert math.isclose(metrics['resolution_gap']['40'],.2,abs_tol=1e-12)
    assert (destination/'retained-history.json').read_bytes()==source.read_bytes()
    for name in ['horizon-comparison','loss-histories']:
        data=(destination/(name+'.png')).read_bytes()
        assert data[:8]==b'\x89PNG\r\n\x1a\n' and min(struct.unpack('>II',data[16:24]))>500
        assert '<svg' in (destination/(name+'.svg')).read_text()
    text=(destination/'summary.md').read_text().lower()
    assert 'synthetic' in text and 'single-seed' in text and 'not a pure extra' in text
    checks.append('Relocated source-only plotting, fixed endpoint arithmetic and model-import isolation')
    before={str(p.relative_to(destination)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in destination.rglob('*') if p.is_file()}
    command('overwrite',source,destination,success=False)
    assert before=={str(p.relative_to(destination)):hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in destination.rglob('*') if p.is_file()}
    checks.append('Existing output refused without changing prior artifacts')
    for name,mutate in [('incomplete',lambda h:h['runs']['640'].pop()),
                        ('reordered',lambda h:h['runs']['320'].reverse()),
                        ('nonfinite',lambda h:h['runs']['640'][0].update(map50_95=float('nan'))),
                        ('invalid-ap',lambda h:h['runs']['640'][0].update(map50_95=1.1))]:
        bad=copy.deepcopy(history);mutate(bad);path=isolated/(name+'.json')
        path.write_text(json.dumps(bad)+'\n');rejected=isolated/'outputs'/name
        command(name,path,rejected,success=False);assert not rejected.exists()
    checks.append('Incomplete, reordered, nonfinite and impossible AP histories refused before output')
    result=dict(status='passed',checks=checks,subprocess_cases=6,synthetic=True,model_calls=0,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in [ROOT/'plot_retained_horizon.py',Path(__file__).resolve()]})
    (output/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    print(json.dumps(run(parser.parse_args().output.resolve()),indent=2))
