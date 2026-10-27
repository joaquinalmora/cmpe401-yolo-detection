"""Public cached AP recovery on known boxes: no model or inference is permitted."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,subprocess,sys,tempfile
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
runner=ROOT/'recover_cached_ap.py'
assert runner.exists(), 'Missing cached-only AP recovery tool'
out=ROOT/'outputs'/('cached-ap-qa-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));out.mkdir()
with tempfile.TemporaryDirectory() as t:
 t=Path(t);(t/'images/test').mkdir(parents=True);(t/'labels/test').mkdir(parents=True)
 image=t/'images/test/example.jpg';Image.new('RGB',(100,100)).save(image)
 label=t/'labels/test/example.txt';label.write_text('0 0.5 0.5 0.2 0.2\n')
 sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 integrity=t/'integrity.json';integrity.write_text(json.dumps({'images':[{'image':image.name,'image_sha256':sha(image),'label_sha256':sha(label)}],'boxes':1}))
 for name,preds in [('perfect',[{'image_id':'example','file_name':image.name,'category_id':1,'bbox':[40,40,20,20],'score':.9}]),('wrong-class',[{'image_id':'example','file_name':image.name,'category_id':2,'bbox':[40,40,20,20],'score':.9}]),('empty',[])]:
  cache=t/(name+'.json');cache.write_text(json.dumps(preds))
  result=subprocess.run([sys.executable,'-B',str(runner),'--predictions',str(cache),'--integrity',str(integrity),'--data-root',str(t),'--output',str(out/name)],capture_output=True,text=True,timeout=60)
  assert result.returncode==0,result.stdout+result.stderr
  d=json.loads((out/name/'metrics.json').read_text())
  assert d['model_inference_calls']==0 and d['ground_truth_boxes']==1 and d['image_count']==1
  if name=='perfect':assert abs(d['metrics']['mAP50-95']-.995)<1e-6
  else:assert d['metrics']['mAP50-95']==0
 # A predeclared cap must select by confidence without model execution.
 cache=t/'cap.json';cache.write_text(json.dumps([{'image_id':'example','file_name':image.name,'category_id':2,'bbox':[40,40,20,20],'score':.99},{'image_id':'example','file_name':image.name,'category_id':1,'bbox':[40,40,20,20],'score':.9}]))
 result=subprocess.run([sys.executable,'-B',str(runner),'--predictions',str(cache),'--integrity',str(integrity),'--data-root',str(t),'--output',str(out/'cap'),'--max-det','1'],capture_output=True,text=True,timeout=60)
 assert result.returncode==0,result.stdout+result.stderr
 capped=json.loads((out/'cap/metrics.json').read_text())
 assert capped['predictions']==1 and capped['metrics']['mAP50-95']==0 and capped['model_inference_calls']==0
(out/'e2e-receipt.json').write_text(json.dumps({'passed':True,'checks':['perfect boxes give known interpolated AP','wrong-class boxes give zero AP','empty predictions give zero AP','cached-only public CLI; no model inference'],'runner_sha256':hashlib.sha256(runner.read_bytes()).hexdigest()},indent=2)+'\n')
print(out/'e2e-receipt.json')
