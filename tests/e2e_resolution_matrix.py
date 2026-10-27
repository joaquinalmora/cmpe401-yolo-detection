"""Public matrix guards plus scalar/cap boundary; optional four-cell real smoke QA."""
import argparse,datetime as dt,importlib.util,json,subprocess,sys,tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1];script=ROOT/'resolution_matrix.py'
assert script.exists(),'Missing resolution matrix runner'
spec=importlib.util.spec_from_file_location('matrix',script);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
with tempfile.TemporaryDirectory(prefix='matrix-qa-') as tmp:
 tmp=Path(tmp);module.dump(tmp/'numeric.json',{'count':np.int64(4),'score':np.float32(.5)})
 assert json.loads((tmp/'numeric.json').read_text())=={'count':4,'score':.5}
 validator=SimpleNamespace(args=SimpleNamespace(max_det=317));module.enforce_cap(validator);assert validator.args.max_det==902
 existing=tmp/'existing';existing.mkdir()
 for extra,needle in [(['--output',str(existing)],'existing output'),(['--checkpoint-320',str(tmp/'missing')],'missing checkpoint')]:
  p=subprocess.run([sys.executable,'-B',str(script),'--output',str(tmp/'fresh'),*extra],capture_output=True,text=True)
  assert p.returncode and needle in p.stderr,p.stderr
  assert not (tmp/'fresh').exists()
p=argparse.ArgumentParser();p.add_argument('--model-qa',action='store_true');p.add_argument('--verify',type=Path);args=p.parse_args()
out=ROOT/'outputs'/('resolution-matrix-qa-'+dt.datetime.now().strftime('%Y%m%dT%H%M%S%f'))
if args.verify:out=args.verify.resolve()
if args.model_qa:
 subprocess.run([sys.executable,'-B',str(script),'--qa','--output',str(out)],check=True)
if args.model_qa or args.verify:
 report=json.loads((out/'receipt.json').read_text());assert report['status']=='complete',report
 assert len(report['cells'])==4
 for cell in report['cells']:
  metrics=json.loads((out/cell['name']/'metrics.json').read_text());assert metrics['images']==4 and metrics['resolved_max_det']==902 and metrics['threads']==2
  cache=np.load(out/cell['name']/'detections.npz')
  assert len(cache['image_names'])==4
  assert sorted(cache['image_names'].tolist())==sorted(p.name for p in (ROOT/'data/smoke/images/val').glob('*.jpg'))
  assert cache['pred_offsets'][-1]==len(cache['pred_boxes'])==len(cache['pred_confidence'])
  assert cache['gt_offsets'][-1]==len(cache['gt_boxes'])==len(cache['gt_classes'])
  expected_gt=sum(len(p.read_text().splitlines()) for p in (ROOT/'data/smoke/labels/val').glob('*.txt'))
  assert len(cache['gt_boxes'])==expected_gt
  assert cache['pred_boxes'].dtype==cache['gt_boxes'].dtype==np.float32
  assert np.isfinite(cache['pred_boxes']).all() and np.isfinite(cache['gt_boxes']).all()
  stats=np.load(out/cell['name']/'stats.npz');assert len(cache['pred_boxes'])==len(stats['conf']);assert stats['tp'].shape[1]==10;assert len(stats['conf'])==len(stats['pred_cls'])==len(stats['tp'])
elif not args.model_qa:out.mkdir()
if args.verify:
 print('Cached QA verification passed');raise SystemExit(0)
(out/'e2e-receipt.json').write_text(json.dumps({'passed':True,'model_qa':args.model_qa,'checks':['numeric JSON boundary','post-init cap902','fresh output guard','missing checkpoint guard']},indent=2))
print(out/'e2e-receipt.json')
