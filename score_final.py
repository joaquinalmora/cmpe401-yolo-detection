"""One claimed, frozen-candidate Ultralytics converted-label final test-dev assessment."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parent
CHECKPOINT='e597b7bb0ffb5f112b4fd5a1fcaeb21ccc8bc3496f6519dcd8ca23af465a38d1'
RECEIPT='e527e03bae3aaea31b848e7fac08643cee24aa68f375082033b05d6148e2eb3c'
CLAIM=ROOT/'outputs/final-test-dev.claim'
SETTINGS={'split':'test','imgsz':640,'batch':2,'conf':.001,'iou':.7,'max_det':300,'device':'cpu','workers':0}


def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def enforce_frozen_cap(validator):
 # on_val_batch_start runs after init_metrics() can raise the default cap.
 validator.args.max_det=SETTINGS['max_det']
 validator.resolved_frozen_settings={key:getattr(validator.args,key) for key in ('split','imgsz','batch','conf','iou','max_det','device')}


def export_scalar(value):
 import numpy as np
 if isinstance(value,np.generic):return value.item()
 raise TypeError(f'Unsupported JSON export value: {type(value).__name__}')


def dump(path,data):
 temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2,default=export_scalar)+'\n');temp.replace(path)


def worker(out):
 import socket
 def offline(*a,**kw):raise RuntimeError('Network disabled')
 socket.socket.connect=offline
 manifest=json.loads((out/'freeze.json').read_text());data=Path(manifest['data_root'])
 os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',VECLIB_MAXIMUM_THREADS='2',YOLO_AUTOINSTALL='false',YOLO_OFFLINE='true',YOLO_CONFIG_DIR=str(out/'settings'),MPLCONFIGDIR=str(out/'mplconfig'))
 from PIL import Image
 from zipfile import ZipFile
 from prepare_data import convert_row,DegenerateBox
 setup=json.loads((ROOT/'reports/setup-receipt.json').read_text())['dataset']['splits']['test']
 archive=data/'VisDrone2019-DET-test-dev.zip'
 assert sha(archive)==setup['sha256'],'Archive differs from setup receipt'
 images=sorted((data/'images/test').glob('*.jpg'));labels=sorted((data/'labels/test').glob('*.txt'))
 assert len(images)==len(labels)==1610
 records=[];boxes=0
 with ZipFile(archive) as zipped:
  for path in images:
   prefix='VisDrone2019-DET-test-dev/'
   image_sha=sha(path)
   assert hashlib.sha256(zipped.read(prefix+'images/'+path.name)).hexdigest()==image_sha
   annotation=zipped.read(prefix+'annotations/'+path.stem+'.txt').decode()
   with Image.open(path) as image:width,height=image.size
   converted=[]
   for row in annotation.splitlines():
    if not row.strip():continue
    try:value=convert_row(row,width,height)
    except DegenerateBox:continue
    if value is not None:converted.append(value)
   expected='\n'.join(converted)+('\n' if converted else '')
   label=data/'labels/test'/f'{path.stem}.txt'
   assert label.read_text()==expected,'Prepared label differs from original archive conversion'
   boxes+=len(converted);records.append({'image':path.name,'image_sha256':image_sha,'label_sha256':sha(label)})
 assert boxes==setup['boxes']==75102
 dump(out/'dataset-integrity.json',{'archive_sha256':sha(archive),'images':records,'boxes':boxes,'setup_receipt_sha256':sha(ROOT/'reports/setup-receipt.json')})
 import yaml
 names=['pedestrian','people','bicycle','car','van','truck','tricycle','awning-tricycle','bus','motor']
 (out/'data.yaml').write_text(yaml.safe_dump({'path':str(data),'train':'images/test','val':'images/test','test':'images/test','names':dict(enumerate(names))}))
 import torch
 import ultralytics
 from ultralytics import YOLO
 torch.set_num_threads(2);torch.set_num_interop_threads(2)
 assert sha(Path(manifest['checkpoint']))==CHECKPOINT
 model=YOLO(manifest['checkpoint'])
 resolved_settings={}
 def threads(validator):torch.set_num_threads(2)
 def enforce(validator):
  enforce_frozen_cap(validator)
  resolved_settings.update(validator.resolved_frozen_settings)
 model.add_callback('on_val_start',threads)
 model.add_callback('on_val_batch_start',enforce)
 metrics=model.val(data=str(out/'data.yaml'),**SETTINGS,save_json=True,save_txt=True,save_conf=True,plots=True,project=str(out),name='evaluation',exist_ok=False,verbose=False)
 dump(out/'metrics.json',{'status':'complete','assessment':'Ultralytics converted-label FINAL test-dev metrics; not official VisDrone challenge AP','settings':SETTINGS,'resolved_settings':resolved_settings,'threads':torch.get_num_threads(),'images':1610,'ground_truth_boxes':boxes,'checkpoint_sha256':CHECKPOINT,'freeze_sha256':sha(out/'freeze.json'),'dataset_integrity_sha256':sha(out/'dataset-integrity.json'),'versions':{'python':sys.version.split()[0],'torch':str(torch.__version__),'ultralytics':ultralytics.__version__},'metrics':metrics.results_dict,'per_class':metrics.summary(),'speed':metrics.speed,'optimizer_updates':0,'caveat':'Ignored regions/others omitted by conversion; max_det300 differs from official500. No tuning or second candidate assessment.'})


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--output',type=Path,required=True);p.add_argument('--checkpoint',type=Path,default=ROOT/'outputs/overnight-640-20261014/train/weights/best.pt');p.add_argument('--data-root',type=Path,default=ROOT/'data/VisDrone')
 for key,value in SETTINGS.items():p.add_argument('--'+key.replace('_','-'),default=value,type=type(value))
 p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
 args=p.parse_args();out=args.output.resolve()
 if args.worker:worker(out);return
 for key,value in SETTINGS.items():
  if getattr(args,key)!=value:p.error('frozen setting cannot change: '+key)
 if out.exists():p.error('existing output refused')
 if CLAIM.exists():p.error('final test-dev already claimed; no automatic retry')
 if not args.checkpoint.is_file():p.error('checkpoint missing')
 if sha(args.checkpoint)!=CHECKPOINT:p.error('checkpoint hash mismatch')
 receipt=ROOT/'outputs/overnight-640-20261014/receipt.json'
 if sha(receipt)!=RECEIPT:p.error('training receipt hash mismatch')
 if not args.data_root.is_dir():p.error('local data missing')
 out.mkdir(parents=True);(out/'settings/Ultralytics').mkdir(parents=True);(out/'mplconfig').mkdir()
 freeze={'candidate':'YOLO11n640 best epoch20, validation-selected before test-dev','checkpoint':str(args.checkpoint.resolve()),'checkpoint_sha256':CHECKPOINT,'training_receipt_sha256':RECEIPT,'data_root':str(args.data_root.resolve()),'settings':SETTINGS,'threads':2,'runner_sha256':sha(Path(__file__)),'created':dt.datetime.now(dt.timezone.utc).isoformat()}
 dump(out/'freeze.json',freeze)
 # Claim is exclusive and durable; never delete it on worker failure.
 try:
  with CLAIM.open('x') as f:
   json.dump({'output':str(out),'freeze_sha256':sha(out/'freeze.json')},f);f.flush();os.fsync(f.fileno())
 except FileExistsError:p.error('final test-dev already claimed')
 import psutil
 started=time.monotonic();peak=0;reason=None
 interrupted=False
 def stop(signum,frame):
  nonlocal interrupted
  interrupted=True
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
 with (out/'worker.log').open('x') as log:
  process=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--output',str(out),'--worker'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  while process.poll() is None:
   try:
    parent=psutil.Process(process.pid);rss=sum(x.memory_info().rss for x in [parent]+parent.children(recursive=True));peak=max(peak,rss)
   except psutil.NoSuchProcess:pass
   if peak>3000000000:reason='memory_limit'
   if time.monotonic()-started>=600:reason='wall_limit'
   if interrupted:reason='interrupted'
   if reason:
    os.killpg(process.pid,signal.SIGTERM)
    try:process.wait(timeout=2)
    except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
    break
   time.sleep(.2)
 metrics=out/'metrics.json';complete=process.returncode==0 and metrics.is_file() and not reason
 result={'status':'complete' if complete else 'partial','returncode':process.returncode,'termination_reason':reason,'wall_seconds':time.monotonic()-started,'peak_tree_rss_bytes':peak,'limits':{'seconds':600,'tree_rss_bytes':3000000000},'freeze_sha256':sha(out/'freeze.json'),'claim_retained':True,'metrics_sha256':sha(metrics) if metrics.exists() else None}
 dump(out/'receipt.json',result);print(json.dumps(result,indent=2))
 if not complete:raise SystemExit(1)

if __name__=='__main__':main()
