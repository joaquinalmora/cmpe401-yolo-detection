"""Reconstruct Ultralytics AP from exported boxes only; never load a model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from collections import defaultdict
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',VECLIB_MAXIMUM_THREADS='2',YOLO_AUTOINSTALL='false',YOLO_OFFLINE='true')


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions',type=Path,required=True)
    p.add_argument('--integrity',type=Path,required=True)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-det',type=int,help='Optional predeclared per-image cap on saved post-NMS predictions')
    args=p.parse_args()
    if args.max_det is not None and args.max_det<1:p.error('max-det must be positive')
    args.output.mkdir(parents=True,exist_ok=False)
    import socket
    def offline(*a,**kw):raise RuntimeError('Network disabled during cached recovery')
    socket.socket.connect=offline
    import numpy as np
    import torch
    torch.set_num_threads(2);torch.set_num_interop_threads(2)
    from PIL import Image
    from types import SimpleNamespace
    from ultralytics.engine.validator import BaseValidator
    from ultralytics.utils.metrics import box_iou,ap_per_class
    import ultralytics
    start=time.monotonic()
    integrity=json.loads(args.integrity.read_text())
    expected={row['image']:row for row in integrity['images']}
    grouped=defaultdict(list)
    for row in json.loads(args.predictions.read_text()):
        assert row['file_name'] in expected and row['image_id']==Path(row['file_name']).stem
        assert 1<=row['category_id']<=10 and 0<=row['score']<=1
        grouped[row['file_name']].append(row)
    raw_count=sum(len(rows) for rows in grouped.values())
    if args.max_det is not None:
        for name,rows in grouped.items():
            grouped[name]=sorted(rows,key=lambda row:-row['score'])[:args.max_det]
    # Preserve export order for tied confidences; images with no predictions add only targets.
    order=list(grouped)+[name for name in expected if name not in grouped]
    tps=[];scores=[];classes=[];targets=[];counts=np.zeros(10,dtype='int64');per_image=[]
    matcher=SimpleNamespace(iouv=torch.linspace(.5,.95,10))
    for name in order:
        label=args.data_root/'labels/test'/f'{Path(name).stem}.txt'
        assert sha(label)==expected[name]['label_sha256'],'Label hash mismatch'
        with Image.open(args.data_root/'images/test'/name) as image:w,h=image.size
        ground=[];target=[]
        for line in label.read_text().splitlines():
            c,x,y,bw,bh=map(float,line.split());c=int(c);target.append(c);counts[c]+=1
            ground.append([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
        rows=grouped[name];box=[];confidence=[];pred_class=[]
        for row in rows:
            x,y,bw,bh=row['bbox'];box.append([x,y,x+bw,y+bh]);confidence.append(row['score']);pred_class.append(row['category_id']-1)
        target=np.asarray(target,dtype='int64');pred_class=np.asarray(pred_class,dtype='int64')
        iou=box_iou(torch.tensor(ground,dtype=torch.float32).reshape(-1,4),torch.tensor(box,dtype=torch.float32).reshape(-1,4))
        tp=BaseValidator.match_predictions(matcher,torch.from_numpy(pred_class),torch.from_numpy(target),iou).numpy()
        tps.append(tp);scores.append(np.asarray(confidence));classes.append(pred_class);targets.append(target)
        per_image.append({'image':name,'predictions':len(rows),'ground_truth':len(target)})
    tp=np.concatenate(tps);conf=np.concatenate(scores);pred_cls=np.concatenate(classes);target_cls=np.concatenate(targets)
    assert len(target_cls)==integrity['boxes']
    result=ap_per_class(tp,conf,pred_cls,target_cls)
    _,_,precision,recall,f1,ap,ids,*_=result
    names=['pedestrian','people','bicycle','car','van','truck','tricycle','awning-tricycle','bus','motor']
    report={'status':'complete_cached_reconstruction','model_inference_calls':0,'optimizer_updates':0,'image_count':len(order),'ground_truth_boxes':len(target_cls),'predictions':len(conf),'source_prediction_count':raw_count,'requested_cached_max_det':args.max_det,'max_predictions_per_image':max(row['predictions'] for row in per_image),'metrics':{'precision':float(precision.mean()),'recall':float(recall.mean()),'mAP50':float(ap[:,0].mean()),'mAP50-95':float(ap.mean())},'per_class':[{'class_id':int(c),'class':names[c],'instances':int(counts[c]),'precision':float(precision[i]),'recall':float(recall[i]),'mAP50':float(ap[i,0]),'mAP50-95':float(ap[i].mean())} for i,c in enumerate(ids)],'predictions_sha256':sha(args.predictions),'integrity_sha256':sha(args.integrity),'runner_sha256':sha(Path(__file__)),'versions':{'ultralytics':ultralytics.__version__,'torch':str(torch.__version__),'numpy':np.__version__},'seconds':time.monotonic()-start,'caveat':'Cached reconstruction uses exported original-pixel boxes rounded to3decimals and confidence to5decimals. Original validator matched unrounded letterboxed tensors. Quantization, resizing and confidence ties can alter final digits. This is not a repeated model assessment or official VisDrone challenge AP.'}
    np.savez_compressed(args.output/'matching-statistics.npz',tp=tp,confidence=conf,predicted_class=pred_cls,target_class=target_cls,ap=ap,classes=ids)
    (args.output/'per-image.json').write_text(json.dumps(per_image,indent=2)+'\n')
    (args.output/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'status':report['status'],'metrics':report['metrics'],'model_inference_calls':0},indent=2))

if __name__=='__main__':main()
