"""Exploratory validation-only 2x2 inference-resolution study; no optimizer updates."""
import argparse,datetime as dt,hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
HASHES={640:'e597b7bb0ffb5f112b4fd5a1fcaeb21ccc8bc3496f6519dcd8ca23af465a38d1',320:'26689fbac66c455477f2219e26195230c553a5d8b0f9e492cf8e0c0027bc18f3'}


def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def numeric(value):
 import numpy as np
 if isinstance(value,np.generic):return value.item()
 raise TypeError(f'Unsupported export type {type(value).__name__}')


def dump(path,value):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,default=numeric)+'\n');tmp.replace(path)


def enforce_cap(validator):validator.args.max_det=902


def worker(out):
 os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',VECLIB_MAXIMUM_THREADS='2',YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_CONFIG_DIR=str(out/'settings'),MPLCONFIGDIR=str(out/'mplconfig'))
 import socket
 def offline(*a,**kw):raise RuntimeError('Network disabled')
 socket.socket.connect=offline
 import numpy as np
 import torch,ultralytics,yaml
 from ultralytics import YOLO
 from ultralytics.models.yolo.detect import DetectionValidator
 from ultralytics.utils import ops
 torch.set_num_threads(2);torch.set_num_interop_threads(2)
 freeze=json.loads((out/'freeze.json').read_text());records=freeze['validation_identity'];manifest_path=out/'validation-images.txt'
 for row in records:
  assert sha(Path(row['image']))==row['image_sha256'] and sha(Path(row['label']))==row['label_sha256']
 manifest_path.write_text('\n'.join(row['image'] for row in records)+'\n')
 names=['pedestrian','people','bicycle','car','van','truck','tricycle','awning-tricycle','bus','motor']
 (out/'data.yaml').write_text(yaml.safe_dump({'path':str(ROOT),'train':str(manifest_path),'val':str(manifest_path),'names':dict(enumerate(names))}))
 for training_size in (320,640):
  checkpoint=Path(freeze['checkpoints'][str(training_size)]['path']);assert sha(checkpoint)==HASHES[training_size]
  for inference_size in (320,640):
   name=f'train{training_size}-infer{inference_size}';cell=out/name;cell.mkdir()
   geometry={'pred_boxes':[],'pred_confidence':[],'pred_classes':[],'gt_boxes':[],'gt_classes':[],'pred_offsets':[0],'gt_offsets':[0],'image_names':[],'original_shapes':[]}
   schema={'boxes':'original-pixel xyxy; float32, unrounded','pred_confidence':'float32','classes':'int64 zero-based','offsets':'int64; image i uses [offset[i]:offset[i+1]]','original_shapes':'int64 height,width','image_names':'Unicode basename in evaluation order'}
   class RecordingValidator(DetectionValidator):
    def update_metrics(self,preds,batch):
     for index,pred in enumerate(preds):
      prepared=self._prepare_batch(index,batch)
      scaled=self.scale_preds(pred,prepared)
      gt=ops.scale_boxes(prepared['imgsz'],prepared['bboxes'].clone(),prepared['ori_shape'],ratio_pad=prepared['ratio_pad'])
      geometry['pred_boxes'].append(scaled['bboxes'].detach().cpu().numpy().astype(np.float32))
      geometry['pred_confidence'].append(pred['conf'].detach().cpu().numpy().astype(np.float32))
      geometry['pred_classes'].append(pred['cls'].detach().cpu().numpy().astype(np.int64))
      geometry['gt_boxes'].append(gt.detach().cpu().numpy().astype(np.float32))
      geometry['gt_classes'].append(prepared['cls'].detach().cpu().numpy().astype(np.int64))
      geometry['pred_offsets'].append(geometry['pred_offsets'][-1]+len(pred['conf']))
      geometry['gt_offsets'].append(geometry['gt_offsets'][-1]+len(prepared['cls']))
      geometry['image_names'].append(Path(prepared['im_file']).name)
      geometry['original_shapes'].append(prepared['ori_shape'])
     # Scaling operates on cloned boxes; original tensors reach the standard metric path.
     return super().update_metrics(preds,batch)
    def get_stats(self):
     arrays_geometry={key:np.concatenate(geometry[key],axis=0) for key in ('pred_boxes','pred_confidence','pred_classes','gt_boxes','gt_classes')}
     arrays_geometry.update({key:np.asarray(geometry[key],dtype=np.int64) for key in ('pred_offsets','gt_offsets','original_shapes')})
     arrays_geometry['image_names']=np.asarray(geometry['image_names'])
     np.savez_compressed(cell/'detections.npz',**arrays_geometry)
     arrays={key:np.concatenate(value,axis=0) for key,value in self.metrics.stats.items()}
     np.savez_compressed(cell/'stats.npz',**arrays)
     dump(cell/'stats-metadata.json',{'iou_thresholds':np.linspace(.5,.95,10).tolist(),'images':self.seen,'stats_sha256':sha(cell/'stats.npz'),'names':self.names,'detection_cache_sha256':sha(cell/'detections.npz'),'geometry_schema':schema})
     return super().get_stats()
   resolved={}
   def start(validator):torch.set_num_threads(2)
   def batch(validator):
    enforce_cap(validator);resolved.update(max_det=validator.args.max_det,imgsz=validator.args.imgsz,conf=validator.args.conf,iou=validator.args.iou,batch=validator.args.batch,device=str(validator.device))
   model=YOLO(str(checkpoint));assert model.ckpt['epoch']==19,'Requires LAST epoch20 checkpoint'
   model.add_callback('on_val_start',start);model.add_callback('on_val_batch_start',batch)
   started=time.perf_counter()
   metrics=model.val(validator=RecordingValidator,data=str(out/'data.yaml'),split='val',imgsz=inference_size,batch=2,conf=.001,iou=.7,max_det=902,device='cpu',workers=0,save_json=False,plots=False,project=str(cell),name='validation',exist_ok=False,verbose=False)
   dump(cell/'metrics.json',{'study':'optional exploratory VALIDATION matrix','training_resolution':training_size,'inference_resolution':inference_size,'checkpoint_epoch':20,'checkpoint_sha256':sha(checkpoint),'images':len(records),'resolved_max_det':resolved['max_det'],'resolved_settings':resolved,'threads':torch.get_num_threads(),'metrics':metrics.results_dict,'per_class':metrics.summary(),'speed':metrics.speed,'wall_seconds':time.perf_counter()-started,'stats_sha256':sha(cell/'stats.npz'),'detection_cache_sha256':sha(cell/'detections.npz'),'geometry_schema':schema,'versions':{'python':sys.version.split()[0],'torch':str(torch.__version__),'ultralytics':ultralytics.__version__},'optimizer_updates':0})
   print(f'{name} complete',flush=True)


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--qa',action='store_true');p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
 for size in (320,640):p.add_argument(f'--checkpoint-{size}',type=Path,default=ROOT/f'outputs/overnight-{size}-20261014/train/weights/last.pt')
 args=p.parse_args();out=args.output.resolve()
 if args.worker:worker(out);return
 if out.exists():p.error('existing output refused')
 checkpoints={}
 for size in (320,640):
  path=getattr(args,f'checkpoint_{size}').resolve()
  if not path.is_file():p.error('missing checkpoint')
  if sha(path)!=HASHES[size]:p.error('checkpoint hash mismatch')
  receipt=ROOT/f'outputs/overnight-{size}-20261014/receipt.json';source=json.loads(receipt.read_text())
  if source['checkpoints']['last.pt']['sha256']!=HASHES[size] or source['worker']['completed_epochs']!=20:p.error('checkpoint receipt mismatch')
  checkpoints[str(size)]={'path':str(path),'sha256':sha(path),'epoch':20,'training_receipt_sha256':sha(receipt)}
 data=ROOT/('data/smoke' if args.qa else 'data/VisDrone')
 images=sorted((data/'images/val').glob('*.jpg'));expected=4 if args.qa else 548
 if len(images)!=expected:p.error('validation image count mismatch')
 records=[]
 for image in images:
  label=data/'labels/val'/f'{image.stem}.txt'
  if not label.is_file():p.error('missing validation label')
  records.append({'image':str(image),'label':str(label),'image_sha256':sha(image),'label_sha256':sha(label)})
 out.mkdir(parents=True);(out/'settings/Ultralytics').mkdir(parents=True);(out/'mplconfig').mkdir()
 dump(out/'freeze.json',{'study':'optional exploratory validation study','qa':args.qa,'checkpoints':checkpoints,'validation_identity':records,'settings':{'inference_sizes':[320,640],'conf':.001,'iou':.7,'max_det':902,'batch':2,'device':'cpu','threads':2},'runner_sha256':sha(Path(__file__)),'created':dt.datetime.now(dt.timezone.utc).isoformat()})
 import psutil
 started=time.monotonic();peak=0;reason=None;interrupted=False
 def stop(signum,frame):
  nonlocal interrupted
  interrupted=True
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
 with (out/'worker.log').open('x') as log:
  proc=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--worker','--output',str(out)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  while proc.poll() is None:
   try:
    parent=psutil.Process(proc.pid);peak=max(peak,sum(x.memory_info().rss for x in [parent]+parent.children(recursive=True)))
   except psutil.NoSuchProcess:pass
   if peak>3000000000:reason='memory_limit'
   if time.monotonic()-started>=600:reason='wall_limit'
   if interrupted:reason='interrupted'
   if reason:
    os.killpg(proc.pid,signal.SIGTERM)
    try:proc.wait(timeout=2)
    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
    break
   time.sleep(.2)
 cells=[]
 for size in (320,640):
  for inference in (320,640):
   name=f'train{size}-infer{inference}';path=out/name/'metrics.json'
   cells.append({'name':name,'status':'complete' if path.exists() else 'incomplete','metrics_sha256':sha(path) if path.exists() else None})
 complete=proc.returncode==0 and not reason and all(c['status']=='complete' for c in cells)
 dump(out/'receipt.json',{'status':'complete' if complete else 'partial','qa':args.qa,'returncode':proc.returncode,'reason':reason,'cells':cells,'wall_seconds':time.monotonic()-started,'peak_tree_rss_bytes':peak,'limits':{'seconds':600,'tree_rss_bytes':3000000000},'freeze_sha256':sha(out/'freeze.json')})
 print(out/'receipt.json')
 if not complete:raise SystemExit(1)

if __name__=='__main__':main()
