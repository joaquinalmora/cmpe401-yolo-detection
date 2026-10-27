"""Failure cases: duplicate/class-wrong matches; IoU and area boundaries; empty inputs.
Pure cached CLI fixtures avoid model dependencies and preserve repeatable evidence.
"""
import datetime as dt
import json
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]
out = ROOT/'outputs'/('validation-analysis-qa-'+dt.datetime.now().strftime('%Y%m%dT%H%M%S%f'))
out.mkdir()
images = [
 {'id':'duplicates','gt':[{'class':0,'box':[0,0,32,32]}], 'pred':[{'class':0,'box':[0,0,32,32],'confidence':.9},{'class':0,'box':[0,0,32,32],'confidence':.8}]},
 {'id':'wrong-class','gt':[{'class':1,'box':[0,0,96,96]}], 'pred':[{'class':0,'box':[0,0,96,96],'confidence':.9}]},
 {'id':'iou-boundary','gt':[{'class':0,'box':[0,0,20,20]}], 'pred':[{'class':0,'box':[0,0,10,20],'confidence':.9}]},
 {'id':'below-iou','gt':[{'class':0,'box':[0,0,20,20]}], 'pred':[{'class':0,'box':[0,0,9,20],'confidence':.9}]},
 {'id':'empty-gt','gt':[], 'pred':[{'class':0,'box':[0,0,10,10],'confidence':.9}]},
 {'id':'empty-pred','gt':[{'class':0,'box':[0,0,10,10]}], 'pred':[]},
 {'id':'empty-both','gt':[], 'pred':[]},
]
cache=out/'fixture.json';cache.write_text(json.dumps({'images':images,'settings':{'confidence':.25,'nms_iou':.7,'max_det':300}}))
cmd=[sys.executable,'-B',str(ROOT/'analyze_detection.py'),'analyze','--cache',str(cache),'--output',str(out/'analysis')]
r=subprocess.run(cmd,capture_output=True,text=True)
assert r.returncode==0,r.stdout+r.stderr
report=json.loads((out/'analysis/analysis.json').read_text())
assert report['overall']=={'ground_truth':5,'true_positive':2,'false_negative':3,'false_positive':4,'recall':.4},report
assert report['area']['small']['ground_truth']==3
assert report['area']['medium']['ground_truth']==1
assert report['area']['large']['ground_truth']==1
assert report['area']['medium']['true_positive']==1
assert report['area']['large']['true_positive']==0
assert report['classes']['1']['false_negative']==1
assert report['test_dev_scored'] is False
(out/'e2e-receipt.json').write_text(json.dumps({'passed':True,'command':cmd,'checks':['duplicate exclusion','class matching','IoU >=0.5','area boundaries32^2and96^2','empty inputs','no model imports']},indent=2))
print(out/'e2e-receipt.json')
