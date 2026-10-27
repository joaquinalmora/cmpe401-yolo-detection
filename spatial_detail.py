"""Fixed validation-only resolution/tile pilot; no training or final assessment."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
ROOT=Path(__file__).resolve().parent;COURSE=ROOT.parent
CHECKPOINT=ROOT/'outputs/overnight-640-20261014/train/weights/best.pt'
CHECKPOINT_SHA='e597b7bb0ffb5f112b4fd5a1fcaeb21ccc8bc3496f6519dcd8ca23af465a38d1'
STOP=False


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path,value):
    tmp=path.with_suffix('.json.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def tile_windows(width,height):
    tw=min(width,math.ceil(5*width/9));th=min(height,math.ceil(5*height/9))
    return [(x,y,x+tw,y+th) for y in sorted({0,height-th}) for x in sorted({0,width-tw})]


def shift_boxes(boxes,x,y,width,height):
    import numpy as np
    boxes=boxes.copy();boxes+=np.array([x,y,x,y]);boxes[:,[0,2]]=np.clip(boxes[:,[0,2]],0,width);boxes[:,[1,3]]=np.clip(boxes[:,[1,3]],0,height);return boxes


def overlap(a,b):
    import numpy as np
    top=np.maximum(a[:2],b[:,:2]);bottom=np.minimum(a[2:],b[:,2:]);intersection=np.maximum(bottom-top,0).prod(1)
    return intersection/((a[2:]-a[:2]).prod()+(b[:,2:]-b[:,:2]).prod(1)-intersection+1e-9)


def merge_nms(boxes,scores,classes,threshold,cap):
    import numpy as np
    order=np.argsort(-scores,kind='stable');kept=[]
    while len(order) and len(kept)<cap:
        first=order[0];kept.append(int(first));rest=order[1:]
        order=rest[(classes[rest]!=classes[first]) | (overlap(boxes[first],boxes[rest])<=threshold)]
    return np.array(kept,dtype=np.int64)


def select_images(qa):
    pool=sorted((ROOT/('data/smoke' if qa else 'data/VisDrone')/'images/val').glob('*.jpg'))
    assert len(pool)==(4 if qa else 548)
    if qa:return pool[:2]
    groups={}
    for p in pool:groups.setdefault(p.name.split('_')[0],[]).append(p)
    # Source-prefix and image choice depend on filenames only, never labels/results.
    selected=sorted(groups,key=lambda g:hashlib.sha256(('cmpe401-spatial-detail-v1|group|'+g).encode()).hexdigest())[:32]
    return [min(groups[g],key=lambda p:hashlib.sha256(('cmpe401-spatial-detail-v1|image|'+p.name).encode()).hexdigest()) for g in selected]


def summarize(records,folder):
    import numpy as np
    import torch
    from types import SimpleNamespace
    from ultralytics.engine.validator import BaseValidator
    from ultralytics.utils.metrics import ap_per_class,box_iou
    tp=[];conf=[];classes=[];targets=[];areas={k:{'ground_truth':0,'matched':0} for k in ['small','medium','large']};false_positives=0
    for r in records:
        boxes=np.array(r['boxes'],dtype=np.float32).reshape(-1,4);scores=np.array(r['scores'],dtype=np.float32);pc=np.array(r['classes'],dtype=np.int64)
        gt=np.array(r['gt_boxes'],dtype=np.float32).reshape(-1,4);gc=np.array(r['gt_classes'],dtype=np.int64)
        ious=box_iou(torch.from_numpy(gt),torch.from_numpy(boxes))
        matched=BaseValidator.match_predictions(SimpleNamespace(iouv=torch.linspace(.5,.95,10)),torch.from_numpy(pc),torch.from_numpy(gc),ious).numpy()
        tp.append(matched);conf.append(scores);classes.append(pc);targets.append(gc)
        area=(gt[:,2:]-gt[:,:2]).prod(1);bins=['small' if a<1024 else 'medium' if a<9216 else 'large' for a in area];used=set()
        for name in bins:areas[name]['ground_truth']+=1
        for j in np.argsort(-scores,kind='stable'):
            if scores[j]<.25:continue
            candidates=[k for k in range(len(gt)) if k not in used and gc[k]==pc[j]]
            if not candidates:false_positives+=1;continue
            _,k=max((float(ious[k,j]),k) for k in candidates)
            if ious[k,j]>=.5:used.add(k);areas[bins[k]]['matched']+=1
            else:false_positives+=1
    arrays={'tp':np.concatenate(tp),'conf':np.concatenate(conf),'pred_cls':np.concatenate(classes),'target_cls':np.concatenate(targets)}
    np.savez_compressed(folder,**arrays)
    values=ap_per_class(arrays['tp'],arrays['conf'],arrays['pred_cls'],arrays['target_cls'],plot=False);ap=values[5];ids=values[6]
    for row in areas.values():row['recall']=row['matched']/row['ground_truth'] if row['ground_truth'] else None
    latencies=[t for r in records for t in r['pipeline_repetitions_seconds']]
    return {'images':len(records),'predictions':len(arrays['conf']),'ground_truth':len(arrays['target_cls']),'mAP50':float(ap[:,0].mean()),'mAP50-95':float(ap.mean()),'small_gt':areas['small']['ground_truth'],'small_matched':areas['small']['matched'],'small_recall_conf025_iou05':areas['small']['recall'],'area':areas,'false_positives_conf025_iou05':false_positives,'false_positives_per_image':false_positives/len(records),'per_class':[{'id':int(c),'instances':int((arrays['target_cls']==c).sum()),'AP50':float(ap[i,0]),'AP50-95':float(ap[i].mean())} for i,c in enumerate(ids)],'pipeline_median_seconds':float(np.median(latencies)),'pipeline_mean_seconds':float(np.mean(latencies)),'pipeline_p90_seconds':float(np.quantile(latencies,.9)),'statistics_sha256':sha(folder)}


def worker(output,stop_at,conditions=('full640','full960','full1280','tiles'),sample_scope='32-prefix group-weighted pilot'):
    global STOP
    def stop(*args):
        global STOP
        STOP=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',VECLIB_MAXIMUM_THREADS='2',YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_CONFIG_DIR=str(output/'settings'),MPLCONFIGDIR=str(output/'mplconfig'))
    (output/'settings/Ultralytics').mkdir(parents=True);(output/'mplconfig').mkdir()
    import socket
    def offline(*args,**kwargs):raise RuntimeError('Network disabled')
    socket.socket.connect=offline
    import cv2,numpy as np,torch,ultralytics
    from ultralytics import YOLO
    torch.set_num_threads(2);torch.set_num_interop_threads(2)
    cfg=json.loads((output/'config.json').read_text())
    for path,expected in cfg['source_sha256'].items():assert sha(path)==expected
    assert sha(CHECKPOINT)==cfg['checkpoint_sha256']==CHECKPOINT_SHA
    for r in cfg['images']:assert sha(r['path'])==r['image_sha256'] and sha(r['label'])==r['label_sha256']
    model=YOLO(str(CHECKPOINT));assert model.ckpt['epoch']==19
    def enforce(predictor):torch.set_num_threads(2);predictor.args.max_det=902
    model.add_callback('on_predict_batch_start',enforce)
    settings=dict(conf=.001,iou=.7,max_det=902,device='cpu',batch=1,rect=False,augment=False,verbose=False,save=False)
    calls=0
    def infer(image,size):
        nonlocal calls
        r=model.predict(image,imgsz=size,**settings)[0];calls+=1
        args=model.predictor.args
        assert args.max_det==902 and torch.get_num_threads()==2 and args.conf==.001 and args.iou==.7 and not args.rect and not args.augment
        return r.boxes.xyxy.cpu().numpy().astype(np.float32),r.boxes.conf.cpu().numpy().astype(np.float32),r.boxes.cls.cpu().numpy().astype(np.int64)
    def pipeline(identity,name,retain_views):
        started=time.perf_counter();image=cv2.imread(identity['path']);assert image is not None;h,w=image.shape[:2]
        views=[(0,0,w,h)] if name!='tiles' else [(0,0,w,h)]+tile_windows(w,h)
        size=640 if name=='tiles' else int(name[4:]);boxes=[];scores=[];classes=[];per_view=[];discarded=0
        for x1,y1,x2,y2 in views:
            b,s,c=infer(image[y1:y2,x1:x2].copy(),size)
            b=shift_boxes(b,x1,y1,w,h);valid=(b[:,2]>b[:,0])&(b[:,3]>b[:,1]);discarded+=int((~valid).sum());b,s,c=b[valid],s[valid],c[valid]
            boxes.append(b);scores.append(s);classes.append(c)
            if retain_views:per_view.append({'crop':[x1,y1,x2,y2],'boxes':b,'scores':s,'classes':c})
        boxes=np.concatenate(boxes);scores=np.concatenate(scores);classes=np.concatenate(classes);before=len(boxes)
        keep=merge_nms(boxes,scores,classes,.7,902);boxes=boxes[keep];scores=scores[keep];classes=classes[keep];elapsed=time.perf_counter()-started
        for view in per_view:
            b=view['boxes'];x1,y1,x2,y2=view['crop'];view.update(predictions=len(b),cap_saturated=len(b)>=902,crop_edge_predictions_within_one_pixel=int(((b[:,0]<=x1+1)|(b[:,1]<=y1+1)|(b[:,2]>=x2-1)|(b[:,3]>=y2-1)).sum()))
            for key in ['boxes','scores','classes']:view[key]=view[key].tolist()
        return {'image':identity['image'],'group':identity['group'],'width':w,'height':h,'boxes':boxes.tolist(),'scores':scores.tolist(),'classes':classes.tolist(),'calls':len(views),'views':views,'per_view':per_view,'pre_merge_count':before,'discarded_zero_area':discarded,'post_merge_count':len(boxes),'final_cap_saturated':len(boxes)>=902,'pipeline_seconds':elapsed,'pipeline_repetitions_seconds':[elapsed],'threads':torch.get_num_threads(),'resolved_max_det':model.predictor.args.max_det}
    names=list(conditions);calls_per_sweep=sum(5 if name=='tiles' else 1 for name in names)
    for name in names:
        for _ in range(3):pipeline(cfg['images'][0],name,False)
    warmup_calls=calls;assert warmup_calls==3*calls_per_sweep
    caches={name:[] for name in names};orders=[]
    for i,identity in enumerate(cfg['images']):
        for repetition in range(3):
            offset=(i+repetition)%len(names);order=names[offset:]+names[:offset];orders.append({'image':identity['image'],'repetition':repetition,'conditions':order})
            for name in order:
                if STOP or time.time()>=stop_at:
                    save(output/'result.json',{'status':'paused','reason':'signal_or_window','completed_images':i,'qa':cfg['qa'],'warmup_calls':warmup_calls,'measured_calls':calls-warmup_calls});return
                record=pipeline(identity,name,repetition==0)
                if repetition==0:
                    gt=[];gc=[]
                    for line in Path(identity['label']).read_text().splitlines():
                        c,x,y,bw,bh=map(float,line.split());gc.append(int(c));gt.append([(x-bw/2)*record['width'],(y-bh/2)*record['height'],(x+bw/2)*record['width'],(y+bh/2)*record['height']])
                    record.update(gt_boxes=np.array(gt,dtype=np.float32).reshape(-1,4).tolist(),gt_classes=gc);caches[name].append(record)
                else:caches[name][-1]['pipeline_repetitions_seconds'].append(record['pipeline_seconds'])
                record_dir=output/'image-caches'/name;record_dir.mkdir(parents=True,exist_ok=True);save(record_dir/(f'{i:04d}.json'),caches[name][-1])
        print(json.dumps({'completed_images':i+1,'total':len(cfg['images'])}),flush=True)
    cells=[]
    for name,records in caches.items():
        save(output/(name+'.json'),records)
        cells.append({'name':name,**summarize(records,output/(name+'-stats.npz')),'cache_sha256':sha(output/(name+'.json'))})
    base=cells[0];gate={}
    for c in cells[1:]:
        ratio=c['pipeline_mean_seconds']/base['pipeline_mean_seconds'];delta=c['mAP50-95']-base['mAP50-95'];recall_delta=c['small_recall_conf025_iou05']-base['small_recall_conf025_iou05'] if base['small_gt'] else None
        large_delta=c['area']['large']['recall']-base['area']['large']['recall'] if base['area']['large']['ground_truth'] else None
        paired=[np.mean(r['pipeline_repetitions_seconds'])/np.mean(b['pipeline_repetitions_seconds']) for r,b in zip(caches[c['name']],caches['full640'],strict=True)]
        gate[c['name']]={'mean_latency_ratio':ratio,'paired_image_latency_ratios':paired,'delta_mAP50-95':delta,'delta_small_recall':recall_delta,'delta_large_recall':large_delta,'advance':bool(ratio<=4 and (delta>=.02 or (recall_delta is not None and recall_delta>=.05)) and large_delta is not None and large_delta>=-.02)}
    eligible=[c for c in cells[1:] if gate[c['name']]['advance']];chosen=min(eligible,key=lambda c:(-c['mAP50-95'],c['pipeline_mean_seconds']))['name'] if eligible else None
    assert calls-warmup_calls==len(cfg['images'])*3*calls_per_sweep
    save(output/'result.json',{'status':'complete','qa':cfg['qa'],'official_test_scored':False,'exploratory_validation_only':True,'optimizer_updates':0,'checkpoint_sha256':CHECKPOINT_SHA,'cells':cells,'advancement_gate':gate,'chosen_for_full_validation':chosen,'execution_order':orders,'settings':settings,'warmup_calls':warmup_calls,'measured_calls':calls-warmup_calls,'sample_scope':sample_scope,'versions':{'torch':str(torch.__version__),'ultralytics':ultralytics.__version__,'numpy':np.__version__},'caveat':'Converted-label Ultralytics AP; ignored/others excluded. Reused validation, group-weighted hash-selected prefix sample (prefixes are a proxy, not verified scenes), no official challenge or final performance claim. Manual fixed-grid tiling, not SAHI package reproduction.'})

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--qa',action='store_true');parser.add_argument('--worker',action='store_true');parser.add_argument('--stop-at',type=float);args=parser.parse_args();output=args.output.resolve()
    if args.worker:worker(output,args.stop_at);return
    assert sha(CHECKPOINT)==CHECKPOINT_SHA
    receipt=ROOT/'outputs/overnight-640-20261014/receipt.json';assert json.loads(receipt.read_text())['checkpoints']['best.pt']['sha256']==CHECKPOINT_SHA
    images=[]
    for image in select_images(args.qa):
        label=image.parents[2]/'labels/val'/(image.stem+'.txt');assert label.is_file()
        images.append({'image':image.name,'group':image.name.split('_')[0],'path':str(image),'label':str(label),'image_sha256':sha(image),'label_sha256':sha(label)})
    manifest=''.join(r['image']+'\n' for r in images);manifest_sha=hashlib.sha256(manifest.encode()).hexdigest()
    if not args.qa:
        assert len(images)==len({r['group'] for r in images})==32
        assert manifest_sha=='7de20032391475684826b23c62ff0062bdbd24348405b2e51eec1e08f0e5a6ce'
    sys.path.insert(0,str(COURSE));from research_stage import run_stage
    sources=[Path(__file__).resolve(),ROOT/'docs/spatial-detail-pilot.md',COURSE/'research_stage.py',COURSE/'time-series-benchmark/scripts/run_weather.py',COURSE/'time-series-benchmark/scripts/run_forda_study_queue.py']
    recipe={'worker_script':str(Path(__file__).resolve()),'qa':args.qa,'source_sha256':{str(p):sha(p) for p in sources},'checkpoint_sha256':CHECKPOINT_SHA,'checkpoint_receipt_sha256':sha(receipt),'images':images,'image_manifest_sha256':manifest_sha,'sample_rule':'32smallestSHA256(cmpe401-spatial-detail-v1|group|+prefix), then smallestSHA256(cmpe401-spatial-detail-v1|image|+filename) within each; group hash order','conditions':['full640','full960','full1280','full640+4tiles640'],'tile_rule':'2x2 cover, ceil(width/1.8),ceil(height/1.8),opposite borders; at least20percent overlap; no edge-box discard','merge':'stable descending-confidence class-aware greedy NMS IoU0.7, max902 for all conditions','gate':'deltaAP95>=.02 or delta smallrecall>=.05, mean latency<=4xfull640, large recall loss<=.02; at most one highest AP then lowest latency','repetitions':3,'warmups_per_condition':3,'timing':'three measured paired passes/image, condition order rotated byimage+repetition; filedecode+crop+preprocess+predict+NMS+coordinate+merge; excludes model load/warmup,labelread,cacheexport,metrics'}
    try:r=run_stage(output,recipe,150 if args.qa else 600,ROOT/'.venv/bin/python')
    except (ValueError,RuntimeError) as error:parser.error(str(error))
    snapshots={}
    for p in sources:
        dest=output/'code-snapshot'/p.relative_to(COURSE);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(p.read_bytes());snapshots[str(p)]=sha(dest)
    save(output/'source-snapshot.json',snapshots);print(json.dumps(r,indent=2))
    if r['status']!='complete':raise SystemExit(1)


if __name__=='__main__':main()
