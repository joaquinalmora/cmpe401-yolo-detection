"""Frozen post-hoc paired prefix uncertainty, using caches only; no model imports."""
import argparse
from datetime import datetime
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import signal
import sys
import time
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',VECLIB_MAXIMUM_THREADS='2')
import numpy as np
ROOT=Path(__file__).resolve().parent;COURSE=ROOT.parent;INPUT=ROOT/'outputs/spatial-confirm-20261015';STOP=False
COLUMNS=['images','small_gt','large_gt','small640','small960','large640','large960','FP640','FP960','time640','time960']


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p,value):
    tmp=p.with_suffix('.json.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)


def verify(mapping):
    for p,expected in mapping.items():assert sha(p)==expected,str(p)


def sources():
    files=[Path(__file__).resolve(),ROOT/'tests/e2e_spatial_cluster_uncertainty.py',ROOT/'docs/spatial-cluster-uncertainty.md',COURSE/'research_stage.py',COURSE/'time-series-benchmark/scripts/run_weather.py',COURSE/'time-series-benchmark/scripts/run_forda_study_queue.py']
    return {str(p):sha(p) for p in files}


def inputs():
    result=json.loads((INPUT/'result.json').read_text());control=json.loads((INPUT/'control.json').read_text());assert result['status']==control['status']=='complete' and not result['official_test_scored']
    assert control['config_sha256']==sha(INPUT/'config.json') and (INPUT/'result.json').read_bytes()==(ROOT/'reports/spatial-confirm-20261015/results.json').read_bytes()
    for c in result['cells']:assert sha(INPUT/(c['name']+'.json'))==c['cache_sha256']
    files=[INPUT/name for name in ['config.json','result.json','control.json','full640.json','full960.json']]+[ROOT/'reports/spatial-confirm-20261015/verification.json',ROOT/'reports/spatial-confirm-20261015/results.json']
    assert json.loads(files[-2].read_text())['passed']
    return {str(p):sha(p) for p in files}


def ious(box,gt):
    if not len(gt):return np.empty(0)
    intersection=np.maximum(0,np.minimum(box[2:],gt[:,2:])-np.maximum(box[:2],gt[:,:2])).prod(1);union=np.prod(box[2:]-box[:2])+np.prod(gt[:,2:]-gt[:,:2],axis=1)-intersection
    return np.divide(intersection,union,out=np.zeros_like(intersection),where=union>0)


def match(row):
    gt=np.asarray(row['gt_boxes'],dtype=float).reshape(-1,4);classes=np.asarray(row['gt_classes']);areas=np.prod(gt[:,2:]-gt[:,:2],axis=1);small=areas<1024;large=areas>=9216;used=np.zeros(len(gt),dtype=bool);fp=0
    predictions=sorted(zip(row['scores'],row['classes'],row['boxes'],strict=True),key=lambda r:-r[0])
    for score,cls,box in predictions:
        if score<.25:continue
        ids=np.flatnonzero((classes==cls)&~used);overlap=ious(np.asarray(box),gt[ids]);best=max(zip(overlap.tolist(),ids.tolist()),default=(0.,-1))
        if best[0]>=.5:used[best[1]]=True
        else:fp+=1
    return np.array([small.sum(),large.sum(),(used&small).sum(),(used&large).sum(),fp],dtype=float)


def aggregate(left,right):
    a={r['image']:r for r in left};b={r['image']:r for r in right};assert len(a)==len(left) and len(b)==len(right) and a.keys()==b.keys();groups={}
    for name in sorted(a):
        if STOP:raise InterruptedError('Stop cached analysis')
        x,y=a[name],b[name];assert x['gt_boxes']==y['gt_boxes'] and x['gt_classes']==y['gt_classes'];group=name.split('_',1)[0];assert x['group']==y['group']==group
        counts0=match(x);counts1=match(y);np.testing.assert_array_equal(counts0[:2],counts1[:2]);assert len(x['pipeline_repetitions_seconds'])==len(y['pipeline_repetitions_seconds'])==3
        row=np.array([1,*counts0[:2],counts0[2],counts1[2],counts0[3],counts1[3],counts0[4],counts1[4],np.mean(x['pipeline_repetitions_seconds']),np.mean(y['pipeline_repetitions_seconds'])])
        groups.setdefault(group,np.zeros(len(COLUMNS)));groups[group]+=row
    names=sorted(groups);return names,np.array([groups[g] for g in names])


def contrasts(totals):
    t=np.asarray(totals)
    def ratio(n,d):return np.divide(n,d,out=np.full(np.shape(n),np.nan),where=d>0)
    return {'small_recall_delta':ratio(t[...,4]-t[...,3],t[...,1]),'large_recall_delta':ratio(t[...,6]-t[...,5],t[...,2]),'FP_per_image_delta':ratio(t[...,8]-t[...,7],t[...,0]),'latency_ratio':ratio(t[...,10],t[...,9])}


def resample(table,draws):return contrasts(table[draws].sum(axis=1))


def bootstrap(table,count=10000,seed=422):
    draws=np.random.default_rng(seed).integers(0,len(table),size=(count,len(table)));sample=resample(table,draws);result={}
    for key,values in sample.items():
        valid=values[np.isfinite(values)];result[key]={'interval95':np.quantile(valid,[.025,.975]).tolist() if len(valid) else None,'undefined_replicates':int(len(values)-len(valid)),'defined_replicates':len(valid)}
    return result,hashlib.sha256(draws.tobytes()).hexdigest()


def fixture():
    def row(name,gt,boxes,timing):return {'image':name,'group':name.split('_',1)[0],'gt_boxes':gt,'gt_classes':[0]*len(gt),'boxes':boxes,'classes':[0]*len(boxes),'scores':[.99-i*.01 for i in range(len(boxes))],'pipeline_repetitions_seconds':[timing]*3}
    small=[0.,0.,10.,10.];large=[20.,20.,120.,120.];extra=[200.,200.,202.,202.];nine=[[float(i*20),0.,float(i*20+10),10.] for i in range(9)]
    a=[row('A_1.jpg',[small,small,large],[small,large],1.),row('A_2.jpg',[small],[],1.),row('B_1.jpg',nine,nine,10.),row('C_1.jpg',[],[extra],2.)]
    b=[row('A_1.jpg',[small,small,large],[small,small,extra],4.),row('A_2.jpg',[small],[small],4.),row('B_1.jpg',nine,[],10.),row('C_1.jpg',[],[extra,extra],4.)]
    return a,b


def qa(output):
    a,b=fixture();names,table=aggregate(a,b);assert names==['A','B','C'];np.testing.assert_array_equal(table.sum(0)[:9],[4,12,1,10,3,1,0,1,3]);point=contrasts(table.sum(0));np.testing.assert_allclose([point[k] for k in point],[-7/12,-1.,.5,22/14])
    names2,table2=aggregate(a[::-1],b[1:]+b[:1]);assert names==names2;np.testing.assert_array_equal(table,table2)
    draws=np.array([[0,0,2],[2,2,2],[1,2,1]]);paired=resample(table,draws);np.testing.assert_allclose(paired['small_recall_delta'][0],2/3);np.testing.assert_allclose(paired['latency_ratio'][0],20/6);assert np.isnan(paired['small_recall_delta'][1]) and np.isnan(paired['large_recall_delta'][1])
    bs,h=bootstrap(table,200);bs2,h2=bootstrap(table,200);assert bs==bs2 and h==h2 and bs['small_recall_delta']['undefined_replicates']>0;assert all(r['defined_replicates']+r['undefined_replicates']==200 for r in bs.values())
    changed=output/'synthetic-cache.json';write(changed,{'before':True});expected={str(changed):sha(changed)};write(changed,{'after':True})
    try:verify(expected)
    except AssertionError:pass
    else:raise AssertionError('Changed cache accepted')
    assert not any(m in sys.modules for m in ['torch','tensorflow','ultralytics'])
    write(output/'synthetic-clusters.json',{'columns':COLUMNS,'names':names,'totals':table.tolist(),'bootstrap':bs,'draws_sha256':h})
    write(output/'result.json',{'status':'complete','qa':True,'unequal_support_pooled_totals':True,'paired_duplicate_draws':True,'undefined_support_no_redraw':True,'row_order_invariant':True,'seed_reproducible':True,'changed_cache_rejected':True,'duplicate_GT_preserved':True,'no_model_imports':True,'model_inference_calls':0})


def production(output):
    cfg=json.loads((output/'config.json').read_text());fp=Path(cfg['freeze']);assert sha(fp)==cfg['freeze_sha256'];frozen=json.loads(fp.read_text());verify(frozen['input_sha256']);verify(frozen['source_sha256'])
    a=json.loads((INPUT/'full640.json').read_text());b=json.loads((INPUT/'full960.json').read_text());original_cfg=json.loads((INPUT/'config.json').read_text());assert [r['image'] for r in a]==[r['image'] for r in original_cfg['images']]
    names,table=aggregate(a,b);assert len(a)==548 and len(names)==76;totals=table.sum(0);np.testing.assert_array_equal(totals[:9],[548,26586,1068,6199,8478,886,867,7631,9197]);point=contrasts(totals);assert abs(float(point['latency_ratio'])-1.9888766678)<1e-9
    # Exact point checks precede all new uncertainty outcomes.
    write(output/'point-verification.json',{'passed':True,'before_interval_computation':True,'columns':COLUMNS,'totals':totals.tolist(),'point':{k:float(v) for k,v in point.items()}})
    uncertainty,draw_sha=bootstrap(table);leave={};all_leave=contrasts(totals[None,:]-table)
    for key,values in all_leave.items():
        finite=np.flatnonzero(np.isfinite(values));lo=finite[np.argmin(values[finite])];hi=finite[np.argmax(values[finite])];leave[key]={'min':float(values[lo]),'min_excluded_prefix':names[lo],'max':float(values[hi]),'max_excluded_prefix':names[hi],'undefined':int(np.sum(~np.isfinite(values))),'all_exclusions':[{'prefix':name,'value':float(v) if np.isfinite(v) else None} for name,v in zip(names,values,strict=True)]}
    write(output/'cluster-totals.json',{'columns':COLUMNS,'groups':names,'totals':table.tolist()});np.savez_compressed(output/'cluster-totals.npz',table=table,groups=np.asarray(names),columns=np.asarray(COLUMNS))
    assert not any(m in sys.modules for m in ['torch','tensorflow','ultralytics'])
    write(output/'result.json',{'status':'complete','qa':False,'post_hoc_exploratory':True,'images':548,'prefix_proxies':76,'seed':422,'replicates':10000,'draw_sha256':draw_sha,'point':{k:float(v) for k,v in point.items()},'bootstrap':uncertainty,'leave_one_prefix_out':leave,'cluster_totals_sha256':sha(output/'cluster-totals.json'),'cluster_npz_sha256':sha(output/'cluster-totals.npz'),'model_inference_calls':0,'model_imports':False,'new_selection_permitted':False,'official_test_scored':False,'limitations':'Unverifiedfilenameprefixsceneproxies; conditionalexposedvalidationcomposition, fixedcheckpointandrecordedtimes; noformalnoninferiority, independentgeneralization orrun-to-runtimingclaim.'})


def worker(output):
    def stop(*args):
        global STOP
        STOP=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop);cfg=json.loads((output/'config.json').read_text());verify(cfg['source_sha256']);verify(cfg['input_sha256']);assert metadata.version('numpy')==cfg['numpy_version']
    def audit(event,args):
        if event=='import' and args[0].split('.')[0] in ['torch','tensorflow','ultralytics']:raise PermissionError('Model packages forbidden in cached analysis')
        if event=='socket.connect':raise PermissionError('Network forbidden in cached analysis')
    sys.addaudithook(audit)
    for name in cfg['source_sha256']:
        p=Path(name);dest=output/'code-snapshot'/p.relative_to(COURSE);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(p.read_bytes())
    if cfg['qa']:qa(output)
    else:production(output)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--qa',action='store_true');parser.add_argument('--prepare',action='store_true');parser.add_argument('--freeze',type=Path);parser.add_argument('--worker',action='store_true');parser.add_argument('--stop-at',type=float);args=parser.parse_args();out=args.output.resolve()
    if args.worker:worker(out);return
    source=sources();input_hash=inputs()
    if args.prepare:
        assert not out.exists();out.mkdir(parents=True);write(out/'analysis-freeze.json',{'source_sha256':source,'input_sha256':input_hash,'seed':422,'replicates':10000,'groups':'exactfirstunderscoreprefix,lexicographic','frozen_before_interval_outcomes':True,'post_hoc_exploratory':True,'numpy_version':metadata.version('numpy')});print(out/'analysis-freeze.json');return
    cfg={'worker_script':str(Path(__file__).resolve()),'source_sha256':source,'input_sha256':input_hash,'qa':args.qa,'experiment_family':'spatial-cluster-20261015','numpy_version':metadata.version('numpy')}
    if not args.qa:
        assert args.freeze;fp=args.freeze.resolve();f=json.loads(fp.read_text());assert f['source_sha256']==source and f['input_sha256']==input_hash and f['numpy_version']==cfg['numpy_version'];cfg.update(freeze=str(fp),freeze_sha256=sha(fp))
        qas=sorted((ROOT/'outputs').glob('spatial-cluster-qa-*/e2e-receipt.json'));assert qas and json.loads(qas[-1].read_text())['passed'];q=json.loads((qas[-1].parent/'config.json').read_text());assert q['source_sha256']==source and q['input_sha256']==input_hash and q['numpy_version']==cfg['numpy_version']
    from zoneinfo import ZoneInfo
    cutoff=datetime(2026,10,16,8,45,tzinfo=ZoneInfo('America/Vancouver')).timestamp();window=min(60 if args.qa else 300,cutoff-time.time());assert window>30
    sys.path.insert(0,str(COURSE));from research_stage import run_stage
    control=run_stage(out,cfg,window,COURSE/'time-series-benchmark/.venv/bin/python');print(json.dumps(control))
    if control['status']!='complete':raise SystemExit(1)


if __name__=='__main__':main()
