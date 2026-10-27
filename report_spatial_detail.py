"""Verify and plot cached spatial-pilot evidence without any model inference."""
from pathlib import Path
import hashlib,json,os
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'outputs/spatial-detail-20261015';DEST=ROOT/'reports/spatial-detail-20261015'
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_CONFIG_DIR=str(OUT/'report-settings'),MPLCONFIGDIR=str(OUT/'report-mpl'))
import numpy as np

def main():
    cfg=json.loads((OUT/'config.json').read_text());result=json.loads((OUT/'result.json').read_text());control=json.loads((OUT/'control.json').read_text())
    assert result['status']==control['status']=='complete' and not result['qa'] and result['optimizer_updates']==0
    assert result['warmup_calls']==24 and result['measured_calls']==768 and not result['official_test_scored']
    assert len(cfg['images'])==len({r['group'] for r in cfg['images']})==32
    manifest=''.join(r['image']+'\n' for r in cfg['images']);assert hashlib.sha256(manifest.encode()).hexdigest()==cfg['image_manifest_sha256']=='7de20032391475684826b23c62ff0062bdbd24348405b2e51eec1e08f0e5a6ce'
    for r in cfg['images']:
        assert '/images/val/' in r['path'] and '/labels/val/' in r['label']
        for path,key in [(r['path'],'image_sha256'),(r['label'],'label_sha256')]:assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==r[key]
    import torch
    torch.set_num_threads(2);torch.set_num_interop_threads(2)
    from ultralytics.utils.metrics import ap_per_class
    from analyze_detection import analyze
    DEST.mkdir(exist_ok=True);verified=[]
    for c in result['cells']:
        records=json.loads((OUT/(c['name']+'.json')).read_text());stats=np.load(OUT/(c['name']+'-stats.npz'))
        assert [r['image'] for r in records]==[r['image'] for r in cfg['images']]
        assert len(records)==32 and all(len(r['pipeline_repetitions_seconds'])==3 for r in records)
        np.testing.assert_array_equal(stats['conf'],np.concatenate([np.array(r['scores'],dtype=np.float32) for r in records]));np.testing.assert_array_equal(stats['target_cls'],np.concatenate([r['gt_classes'] for r in records]))
        cached=[]
        for row,identity in zip(records,cfg['images'],strict=True):
            boxes=np.array(row['boxes'],dtype=np.float32).reshape(-1,4);scores=np.array(row['scores']);cls=np.array(row['classes'])
            assert len(boxes)==len(scores)==len(cls)<=902 and np.isfinite(boxes).all() and np.isfinite(scores).all()
            assert row['calls']==len(row['per_view'])==(5 if c['name']=='tiles' else 1)
            assert row['pre_merge_count']==sum(v['predictions'] for v in row['per_view'])
            assert row['threads']==2 and row['resolved_max_det']==902
            if len(boxes):assert (boxes[:,[0,2]]>=0).all() and (boxes[:,[1,3]]>=0).all() and (boxes[:,[0,2]]<=row['width']).all() and (boxes[:,[1,3]]<=row['height']).all()
            expected=[];classes=[]
            for line in Path(identity['label']).read_text().splitlines():
                k,x,y,w,h=map(float,line.split());classes.append(int(k));expected.append([(x-w/2)*row['width'],(y-h/2)*row['height'],(x+w/2)*row['width'],(y+h/2)*row['height']])
            np.testing.assert_array_equal(np.array(expected,dtype=np.float32),np.array(row['gt_boxes'],dtype=np.float32));assert classes==row['gt_classes']
            cached.append({'id':row['image'],'gt':[{'class':k,'box':box} for k,box in zip(classes,row['gt_boxes'],strict=True)],'pred':[{'class':int(k),'box':b.tolist(),'confidence':float(s)} for k,b,s in zip(cls,boxes,scores,strict=True)]})
        ap=ap_per_class(stats['tp'],stats['conf'],stats['pred_cls'],stats['target_cls'],plot=False)[5]
        assert abs(float(ap.mean())-c['mAP50-95'])<1e-12 and abs(float(ap[:,0].mean())-c['mAP50'])<1e-12
        diagnostic=DEST/(c['name']+'-diagnostic')
        if not diagnostic.exists():
            source=DEST/(c['name']+'-diagnostic-input.json');source.write_text(json.dumps({'images':cached}));analyze(source,diagnostic);source.unlink()
        a=json.loads((diagnostic/'analysis.json').read_text())
        for area,m in c['area'].items():assert (m['ground_truth'],m['matched'])==(a['area'][area]['ground_truth'],a['area'][area]['true_positive'])
        assert c['false_positives_conf025_iou05']==a['overall']['false_positive']
        times=[t for r in records for t in r['pipeline_repetitions_seconds']];assert abs(float(np.mean(times))-c['pipeline_mean_seconds'])<1e-12
        verified.append({'condition':c['name'],'cache_sha256':hashlib.sha256((OUT/(c['name']+'.json')).read_bytes()).hexdigest(),'AP_recomputed':True,'independent_existing_error_analyzer_area_recall_and_FP_match':True,'GT_original_labels_match':True,'all_96_times_match':True})
    base=result['cells'][0];qual=[]
    for c in result['cells'][1:]:
        m=result['advancement_gate'][c['name']];ratio=c['pipeline_mean_seconds']/base['pipeline_mean_seconds'];assert abs(ratio-m['mean_latency_ratio'])<1e-12
        gate=ratio<=4 and (c['mAP50-95']-base['mAP50-95']>=.02 or c['area']['small']['recall']-base['area']['small']['recall']>=.05) and c['area']['large']['recall']-base['area']['large']['recall']>=-.02
        assert gate==m['advance']
        if gate:qual.append(c)
    chosen=min(qual,key=lambda c:(-c['mAP50-95'],c['pipeline_mean_seconds']))['name'] if qual else None;assert chosen==result['chosen_for_full_validation']
    verification={'passed':True,'conditions':verified,'manifest_and_32_prefixes_match':True,'call_counts_match':True,'gate_independently_recomputed':True,'chosen':chosen,'model_inference_calls':0,'control_sha256':hashlib.sha256((OUT/'control.json').read_bytes()).hexdigest()}
    (DEST/'verification.json').write_text(json.dumps(verification,indent=2)+'\n');(DEST/'results.json').write_bytes((OUT/'result.json').read_bytes())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4));colors=['#48627c','#298779','#c1842b','#9b586c']
    for c,color in zip(result['cells'],colors,strict=True):
        ratio=c['pipeline_mean_seconds']/base['pipeline_mean_seconds'];axes[0].scatter(ratio,c['mAP50-95'],s=60,color=color,label=c['name']);axes[0].annotate(c['name'],(ratio,c['mAP50-95']),xytext=(4,5),textcoords='offset points',fontsize=8)
    axes[0].axvline(4,color='grey',linestyle='--',linewidth=1);axes[0].set_xlabel('Mean pipeline latency / full640');axes[0].set_ylabel('Converted-label mAP50–95');axes[0].grid(alpha=.2)
    x=np.arange(4)
    for offset,area,color in [(-.18,'small','#568eac'),(.18,'large','#b18a57')]:axes[1].bar(x+offset,[c['area'][area]['recall'] for c in result['cells']],width=.36,label=area,color=color)
    axes[1].set_xticks(x,[c['name'] for c in result['cells']],fontsize=8);axes[1].set_ylabel('Recall at confidence .25 / IoU .50');axes[1].legend();axes[1].set_ylim(0,1);axes[1].grid(axis='y',alpha=.2)
    fig.suptitle('Fixed 32-prefix validation pilot — reused development data');fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(DEST/('spatial-detail.'+ext),dpi=160)
    lines=['# Spatial-detail validation pilot — October 15, 2026','',f"Selected for a separately frozen full-validation comparison: **{chosen or 'none'}**. This choice uses only the prespecified pilot gate; it is not a new final assessment.",'','| Condition | mAP50 | mAP50–95 | Small recall | Large recall | Mean ms/image | Cost / F640 | Advances |','|---|---:|---:|---:|---:|---:|---:|---|']
    for c in result['cells']:
        ratio=c['pipeline_mean_seconds']/base['pipeline_mean_seconds'];passes=result['advancement_gate'][c['name']]['advance'] if c['name']!='full640' else False
        lines.append(f"| {c['name']} | {c['mAP50']:.4f} | {c['mAP50-95']:.4f} | {c['area']['small']['recall']:.3%} | {c['area']['large']['recall']:.3%} | {c['pipeline_mean_seconds']*1000:.2f} | {ratio:.2f}× | {'yes' if passes else 'reference' if c['name']=='full640' else 'no'} |")
    lines+=['','Gate: gain ≥0.02 mAP50–95 or ≥5 percentage points small-object recall; mean complete-pipeline latency ≤4×F640; large-object recall loss ≤2 percentage points. At most one qualifier advances, highest AP then lower latency. These are exploratory practical criteria, not significance claims.','','![Quality and measured latency](spatial-detail.png)','','All methods use the same epoch20 checkpoint, square preprocessing, batch1, CPU2, confidence0.001, per-view class-aware NMS0.7 and effective per-view/final max_det902. Tiling recomputes full640 context plus four tile640 views each pass, translates once and applies the same final merge as full-frame conditions. No edge-box rejection or outcome-selected threshold was added. Each condition retains its first measured pass for quality, all per-view/merged full-precision caches and96pipeline timings (three passes for each32images). Warmups24+measured768=792explicit prediction calls. Timing includes decode/crops/preprocess/inference/restore/merge, excluding metrics/export. Full control runtime also includes setup and warmup.','',f"Worker completed normally in {control['wall_seconds']:.2f}s, peak sampled RSS {control['peak_tree_rss_bytes']/1e6:.1f}MB, within600s/3GB and charged to the shared budget. Four-arm real-model E2E passed before production. Independent cached verification reproduces the exact32-prefix manifest, original GT labels, AP from saved statistics, all latency aggregates, gate/selection, and size-recall/false-positive counts through the existing separate error analyzer.",'','The32images are one per hash-selected filename prefix, a grouping proxy rather than verified independent scenes. This equal-group sample is not representative of image-weighted whole-validation performance. It reuses exposed development data. Converted labels exclude ignored/others; AP and size recall are not official VisDrone challenge metrics. Small/medium/large support, per-class AP, false positives, cap saturation, crop-edge counts, paired latency ratios and every condition remain in cached receipts. There is no fresh test-dev scoring, training, model download, SOTA or generalization claim.','','Next: if a condition qualifies, freeze one paired F640-versus-selected comparison over all548validation images under the remaining shared budget. Keep test-dev closed. If none qualifies, retain this negative/tradeoff result and do not expand a blind tiling grid.','','[Frozen protocol](../../docs/spatial-detail-pilot.md) · [Verification](verification.json) · [All metrics](results.json) · [Raw caches and control receipt](../../outputs/spatial-detail-20261015/). Recreate this report without inference with `.venv/bin/python -B report_spatial_detail.py`.']
    (DEST/'summary.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'verified':True,'selected':chosen,'wall_seconds':control['wall_seconds'],'cells':[{k:c[k] for k in ['name','mAP50-95','small_recall_conf025_iou05','pipeline_mean_seconds']} for c in result['cells']]}))


if __name__=='__main__':main()
