"""Offline validation prediction cache and deterministic error diagnostics."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import time
ROOT = Path(__file__).resolve().parent


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def dump(path,value):
    path.write_text(json.dumps(value,indent=2)+'\n')


def iou(a,b):
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union else 0


def analyze(cache,out):
    content=json.loads(cache.read_text())
    areas={name:{'ground_truth':0,'true_positive':0} for name in ('small','medium','large')}
    classes={}
    examples=[]
    for image in content['images']:
        gt=image['gt']; used=set(); false=[]
        for index,g in enumerate(gt):
            key=str(g['class']);classes.setdefault(key,{'ground_truth':0,'true_positive':0,'false_negative':0,'false_positive':0})
            classes[key]['ground_truth']+=1
            box=g['box'];area=(box[2]-box[0])*(box[3]-box[1])
            g['_area']='small' if area<1024 else 'medium' if area<9216 else 'large'
            areas[g['_area']]['ground_truth']+=1
        for pred in sorted(image['pred'],key=lambda p:-p['confidence']):
            if pred['confidence']<.25:continue
            key=str(pred['class']);classes.setdefault(key,{'ground_truth':0,'true_positive':0,'false_negative':0,'false_positive':0})
            candidates=[(iou(pred['box'],g['box']),index) for index,g in enumerate(gt) if index not in used and pred['class']==g['class']]
            score,index=max(candidates,default=(0,-1))
            if score>=.5:
                used.add(index);classes[key]['true_positive']+=1;areas[gt[index]['_area']]['true_positive']+=1
            else:
                classes[key]['false_positive']+=1;false.append(pred)
        missed=[{k:v for k,v in g.items() if k!='_area'} for index,g in enumerate(gt) if index not in used]
        for g in missed:classes[str(g['class'])]['false_negative']+=1
        if missed or false:examples.append({'image':image['id'],'missed':missed,'false_positive':false})
    for row in areas.values():row['recall']=row['true_positive']/row['ground_truth'] if row['ground_truth'] else None
    overall={key:sum(row[key] for row in classes.values()) for key in ('ground_truth','true_positive','false_negative','false_positive')}
    overall['recall']=overall['true_positive']/overall['ground_truth'] if overall['ground_truth'] else None
    report={'cache_sha256':sha(cache),'test_dev_scored':False,'image_count':len(content['images']), 'settings':{'confidence':.25,'match_iou':.5,'matching':'descending confidence, highest IoU unmatched same-class GT'},'overall':overall,'area':areas,'classes':classes,'representative_errors':sorted(examples,key=lambda e:-(len(e['missed'])+len(e['false_positive'])))[:12], 'caveat':'Converted labels omit ignored regions/others; false positives can include ignored-region detections. These are validation diagnostics, not official VisDrone AP.'}
    out.mkdir(parents=True,exist_ok=False)
    dump(out/'analysis.json',report)
    # All image errors retained for reranking; top12 are a reproducible representative selection.
    dump(out/'image-errors.json',examples)
    lines=['# Validation detection diagnostics','',report['caveat'],'',f"Images: {report['image_count']}; confidence 0.25; matching IoU >=0.5.",'','| Area | GT | Matched | Recall |','|---|---:|---:|---:|']
    for name,row in areas.items():lines.append(f"| {name} | {row['ground_truth']} | {row['true_positive']} | {row['recall']} |")
    (out/'report.md').write_text('\n'.join(lines)+'\n')


def predict(args):
    out=args.output.resolve()
    if out.exists():raise ValueError('Use fresh output')
    receipt=json.loads(args.receipt.read_text())
    checkpoint=args.checkpoint.resolve()
    assert sha(checkpoint)==receipt['checkpoints']['best.pt']['sha256'],'Checkpoint receipt hash mismatch'
    assert receipt['test_dev_scored'] is False
    images=sorted((ROOT/'data/VisDrone/images/val').glob('*.jpg'))
    assert len(images)==548
    out.mkdir(parents=True)
    (out/'settings/Ultralytics').mkdir(parents=True)
    os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',VECLIB_MAXIMUM_THREADS='2',YOLO_AUTOINSTALL='false',YOLO_OFFLINE='true',YOLO_CONFIG_DIR=str(out/'settings'))
    import socket
    def offline(*a,**kw):raise RuntimeError('Network disabled')
    socket.socket.connect=offline
    import torch
    import ultralytics
    from ultralytics import YOLO
    from PIL import Image
    torch.set_num_threads(2);torch.set_num_interop_threads(2)
    model=YOLO(str(checkpoint))
    kwargs=dict(imgsz=args.imgsz,conf=.25,iou=.7,max_det=300,device='cpu',verbose=False,save=False)
    # select_device resets CPU threads during initial predictor construction.
    model.predict(str(images[0]),**kwargs)
    torch.set_num_threads(2)
    for _ in range(3):model.predict(str(images[0]),**kwargs)
    subset=images[:32]
    latency=[]
    for path in subset:
        start=time.perf_counter();model.predict(str(path),**kwargs);latency.append(time.perf_counter()-start)
    records=[]
    for position,path in enumerate(images):
        with Image.open(path) as image:width,height=image.size
        label=ROOT/'data/VisDrone/labels/val'/f'{path.stem}.txt'
        gt=[]
        for line in label.read_text().splitlines():
            cls,cx,cy,w,h=map(float,line.split());gt.append({'class':int(cls),'box':[(cx-w/2)*width,(cy-h/2)*height,(cx+w/2)*width,(cy+h/2)*height]})
        result=model.predict(str(path),**kwargs)[0]
        predictions=[{'class':int(cls),'confidence':float(conf),'box':list(map(float,box))} for box,conf,cls in zip(result.boxes.xyxy.tolist(),result.boxes.conf.tolist(),result.boxes.cls.tolist())]
        records.append({'id':path.name,'width':width,'height':height,'image_sha256':sha(path),'label_sha256':sha(label),'gt':gt,'pred':predictions})
        if position%50==0:print(f'{position+1}/548',flush=True)
    dump(out/'predictions.json',{'images':records,'settings':kwargs,'checkpoint_sha256':sha(checkpoint),'receipt_sha256':sha(args.receipt),'runner_sha256':sha(Path(__file__)),'test_dev_scored':False,'versions':{'torch':str(torch.__version__),'ultralytics':ultralytics.__version__},'latency':{'pipeline':'single image filepath read/preprocess/inference/NMS; perf_counter wall time','threads':torch.get_num_threads(),'warmup':3,'subset':[p.name for p in subset],'seconds':latency,'median_seconds':statistics.median(latency),'mean_seconds':statistics.mean(latency)}})
    analyze(out/'predictions.json',out/'analysis')


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='mode',required=True)
    p=sub.add_parser('analyze');p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p=sub.add_parser('predict');p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--receipt',type=Path,required=True);p.add_argument('--imgsz',type=int,choices=[320,640],required=True);p.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.mode=='analyze':analyze(args.cache,args.output)
    else:predict(args)

if __name__=='__main__':main()
