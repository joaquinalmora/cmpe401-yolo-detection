"""Real prediction/crop/merge/cache E2E before the exploratory spatial pilot.
Failures: crop holes/off-by-one, wrong coordinate shift, class-agnostic suppression,
missing full context, changed caps/threads, unordered identities, unsafe overwrite.
"""
from pathlib import Path
from datetime import datetime,timezone
import importlib.util,json,subprocess
import numpy as np
ROOT=Path(__file__).resolve().parents[1];SCRIPT=ROOT/'spatial_detail.py'
assert SCRIPT.exists(),'Missing bounded spatial detail runner'
spec=importlib.util.spec_from_file_location('spatial',SCRIPT);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
for w,h in [(1920,1080),(1919,1079)]:
 windows=m.tile_windows(w,h);assert len(windows)==4
 cover=np.zeros((h,w),dtype=bool)
 for x1,y1,x2,y2 in windows:
  assert 0<=x1<x2<=w and 0<=y1<y2<=h;cover[y1:y2,x1:x2]=True
 assert cover.all()
np.testing.assert_array_equal(m.shift_boxes(np.array([[0.,0.,10.,10.]]),10,20,100,100),[[10,20,20,30]])
boxes=np.array([[0,0,10,10],[0,0,10,10],[0,0,10,10],[20,20,30,30]],dtype=np.float32)
keep=m.merge_nms(boxes,np.array([.9,.8,.7,.6]),np.array([0,0,1,0]),.7,902)
assert keep.tolist()==[0,2,3]
assert len(m.merge_nms(np.tile([[0,0,1,1]],(905,1))+np.arange(905)[:,None]*2,np.linspace(1,.1,905),np.zeros(905),.7,902))==902
assert m.merge_nms(np.empty((0,4)),np.empty(0),np.empty(0),.7,902).size==0
OUT=ROOT/'outputs'/('spatial-detail-qa-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
cmd=[str(ROOT.parent/'time-series-benchmark/.venv/bin/python'),'-B',str(SCRIPT),'--qa','--output',str(OUT)]
r=subprocess.run(cmd,capture_output=True,text=True,timeout=180);assert r.returncode==0,r.stdout+r.stderr
result=json.loads((OUT/'result.json').read_text());cfg=json.loads((OUT/'config.json').read_text())
assert result['status']=='complete' and result['qa'] and result['official_test_scored'] is False
assert len(cfg['images'])==2 and len(result['cells'])==4
assert result['warmup_calls']==24 and result['measured_calls']==48
for cell in result['cells']:
 cache=json.loads((OUT/(cell['name']+'.json')).read_text());assert len(cache)==2
 assert [r['image'] for r in cache]==[r['image'] for r in cfg['images']]
 for row in cache:
  assert row['calls']==(5 if cell['name']=='tiles' else 1)
  assert len(row['pipeline_repetitions_seconds'])==3 and len(row['per_view'])==row['calls']
  assert sum(v['predictions'] for v in row['per_view'])==row['pre_merge_count']
  assert len(row['scores'])==len(row['classes'])==len(row['boxes'])<=902
  assert row['threads']==2 and row['resolved_max_det']==902
  b=np.array(row['boxes']).reshape(-1,4);assert np.isfinite(b).all()
  if len(b):assert (b[:,0]>=0).all() and (b[:,2]<=row['width']+1e-3).all() and (b[:,1]>=0).all() and (b[:,3]<=row['height']+1e-3).all()
  assert len(row['gt_boxes'])==len(row['gt_classes'])
 assert cell['images']==2 and cell['predictions']>=0 and cell['ground_truth']>0
ledger=json.loads((ROOT.parent/'outputs/phase2-pilots-20261015/state.json').read_text());assert ledger['active_stage'] is None
assert any(r['output']==str(OUT) and r['status']=='complete' for r in ledger['stage_receipts'])
r=subprocess.run(cmd,capture_output=True,text=True,timeout=15);assert r.returncode!=0
(OUT/'e2e-receipt.json').write_text(json.dumps({'passed':True,'checks':['odd and even crop coverage','source coordinate shift','class-aware duplicate NMS','empty detections','four real inference arms on two images','full context plus four tiles','actual cap902 and CPU2','cached original-pixel bounds and GT alignment','budget charged and output overwrite refused']},indent=2)+'\n');print(OUT/'e2e-receipt.json')
