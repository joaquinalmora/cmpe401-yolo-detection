"""Public CLI rejects unsafe final evaluation before importing model libraries."""
import datetime as dt
import importlib.util
import numpy as np
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
runner=ROOT/'score_final.py'
assert runner.exists(),'Missing final evaluator'
spec=importlib.util.spec_from_file_location('final_export',runner)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
validator=SimpleNamespace(args=SimpleNamespace(max_det=461,imgsz=640,batch=2,conf=.001,iou=.7,device='cpu',split='test'))
module.enforce_frozen_cap(validator)
assert validator.args.max_det==300
assert validator.resolved_frozen_settings['max_det']==300
assert validator.resolved_frozen_settings['split']=='test'
with tempfile.TemporaryDirectory(prefix='final-export-') as numeric_tmp:
    exported=Path(numeric_tmp)/'summary.json'
    module.dump(exported,{'per_class':[{'Class':'pedestrian','Images':np.int64(1610),'Instances':np.int64(8844),'Precision':np.float64(.342),'Recall':np.float32(.256)}]})
    loaded=json.loads(exported.read_text())
    assert loaded['per_class'][0]['Images']==1610
    assert isinstance(loaded['per_class'][0]['Images'],int)
    assert abs(loaded['per_class'][0]['Recall']-.256)<1e-6
checks=['post-init validator callback restores cap461to300 and records actual settings','NumPy per-class integer/float scalar export preserves numeric JSON types']
with tempfile.TemporaryDirectory(prefix='final-guards-') as tmp:
 tmp=Path(tmp)
 fixture=tmp/'fixture'
 run_dir=fixture/'outputs/overnight-640-20261014'
 (run_dir/'train/weights').mkdir(parents=True)
 shutil.copy2(runner,fixture/'score_final.py')
 shutil.copy2(ROOT/'outputs/overnight-640-20261014/receipt.json',run_dir/'receipt.json')
 (run_dir/'train/weights/best.pt').symlink_to(ROOT/'outputs/overnight-640-20261014/train/weights/best.pt')
 fixture_runner=fixture/'score_final.py'
 def reject(extra,needle,script=fixture_runner):
  result=subprocess.run([sys.executable,'-B',str(script),'--output',str(tmp/'fresh'),*extra],capture_output=True,text=True)
  assert result.returncode!=0 and needle in result.stderr,(result.stdout,result.stderr)
  assert not (tmp/'fresh').exists()
  checks.append(needle)
 reject(['--checkpoint',str(tmp/'missing')],'checkpoint missing')
 bad=tmp/'bad.pt';bad.write_text('not weights')
 reject(['--checkpoint',str(bad)],'checkpoint hash mismatch')
 reject(['--split','val'],'split')
 reject(['--imgsz','320'],'imgsz')
 reject(['--conf','.25'],'conf')
 reject(['--batch','1'],'batch')
 reject(['--data-root',str(tmp/'missing-data')],'local data missing')
 existing=tmp/'existing';existing.mkdir()
 reject(['--output',str(existing)],'existing output')
 # Isolate the durable claim fixture by copying the public CLI to a temporary project.
 (fixture/'outputs/final-test-dev.claim').write_text('already claimed')
 reject([],'already claimed',fixture/'score_final.py')
out=ROOT/'outputs'/('final-guards-'+dt.datetime.now().strftime('%Y%m%dT%H%M%S%f'));out.mkdir()
(out/'e2e-receipt.json').write_text(json.dumps({'passed':True,'checks':checks,'command':[sys.executable,'-B',str(Path(__file__).resolve())]},indent=2))
print(out/'e2e-receipt.json')
