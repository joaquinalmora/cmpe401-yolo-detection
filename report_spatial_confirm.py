"""Cached-only all-validation comparison report; never loads a checkpoint or runs inference."""
from pathlib import Path
from collections import Counter
import hashlib,json,os
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'outputs/spatial-confirm-20261015';DEST=ROOT/'reports/spatial-confirm-20261015'
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_CONFIG_DIR=str(OUT/'report-settings'),MPLCONFIGDIR=str(OUT/'report-mpl'))
import numpy as np


def main():
    cfg=json.loads((OUT/'config.json').read_text());result=json.loads((OUT/'result.json').read_text());control=json.loads((OUT/'control.json').read_text())
    assert result['status']==control['status']=='complete' and not result['qa']
    assert result['frozen_selected_condition']==cfg['selected_from_pilot']=='full960' and not result['new_selection_permitted']
    assert len(cfg['images'])==548 and result['warmup_calls']==6 and result['measured_calls']==3288 and not result['official_test_scored']
    assert [c['name'] for c in result['cells']]==['full640','full960']
    assert [r['image'] for r in cfg['images']]==[p.name for p in sorted((ROOT/'data/VisDrone/images/val').glob('*.jpg'))]
    import torch
    torch.set_num_threads(2);torch.set_num_interop_threads(2)
    from ultralytics.utils.metrics import ap_per_class
    from analyze_detection import analyze
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    DEST.mkdir(exist_ok=True);checks=[];times={};group_gt={}
    for c in result['cells']:
        path=OUT/(c['name']+'.json');assert hashlib.sha256(path.read_bytes()).hexdigest()==c['cache_sha256']
        records=json.loads(path.read_text());assert len(records)==548 and [r['image'] for r in records]==[r['image'] for r in cfg['images']]
        assert len(list((OUT/'image-caches'/c['name']).glob('*.json')))==548
        stats=np.load(OUT/(c['name']+'-stats.npz'));assert hashlib.sha256((OUT/(c['name']+'-stats.npz')).read_bytes()).hexdigest()==c['statistics_sha256']
        np.testing.assert_array_equal(stats['conf'],np.concatenate([np.array(r['scores'],dtype=np.float32) for r in records]));np.testing.assert_array_equal(stats['pred_cls'],np.concatenate([r['classes'] for r in records]));np.testing.assert_array_equal(stats['target_cls'],np.concatenate([r['gt_classes'] for r in records]))
        ap=ap_per_class(stats['tp'],stats['conf'],stats['pred_cls'],stats['target_cls'],plot=False)[5];assert abs(float(ap.mean())-c['mAP50-95'])<1e-12 and abs(float(ap[:,0].mean())-c['mAP50'])<1e-12
        cached=[];all_times=[];means=[]
        for i,(row,identity) in enumerate(zip(records,cfg['images'],strict=True)):
            assert row==json.loads((OUT/'image-caches'/c['name']/(f'{i:04d}.json')).read_text())
            assert row['calls']==1 and len(row['per_view'])==1 and row['threads']==2 and row['resolved_max_det']==902 and len(row['boxes'])<=902
            assert len(row['pipeline_repetitions_seconds'])==3;all_times.extend(row['pipeline_repetitions_seconds']);means.append(float(np.mean(row['pipeline_repetitions_seconds'])))
            assert '/images/val/' in identity['path'] and '/labels/val/' in identity['label']
            for key,digest in [('path','image_sha256'),('label','label_sha256')]:assert hashlib.sha256(Path(identity[key]).read_bytes()).hexdigest()==identity[digest]
            expected=[];classes=[]
            for line in Path(identity['label']).read_text().splitlines():
                k,x,y,w,h=map(float,line.split());classes.append(int(k));expected.append([(x-w/2)*row['width'],(y-h/2)*row['height'],(x+w/2)*row['width'],(y+h/2)*row['height']])
            np.testing.assert_array_equal(np.array(expected,dtype=np.float32).reshape(-1,4),np.array(row['gt_boxes'],dtype=np.float32).reshape(-1,4));assert classes==row['gt_classes']
            boxes=np.array(row['boxes'],dtype=np.float32).reshape(-1,4);assert np.isfinite(boxes).all()
            if len(boxes):assert (boxes>=0).all() and (boxes[:,[0,2]]<=row['width']).all() and (boxes[:,[1,3]]<=row['height']).all()
            cached.append({'id':row['image'],'gt':[{'class':k,'box':b} for k,b in zip(classes,row['gt_boxes'],strict=True)],'pred':[{'class':k,'box':b,'confidence':s} for k,b,s in zip(row['classes'],row['boxes'],row['scores'],strict=True)]})
            group_gt.setdefault(row['group'],0)
        assert abs(float(np.mean(all_times))-c['pipeline_mean_seconds'])<1e-12;assert abs(float(np.median(all_times))-c['pipeline_median_seconds'])<1e-12
        diagnostic=DEST/(c['name']+'-diagnostic')
        if not diagnostic.exists():
            p=DEST/(c['name']+'-diagnostic-input.json');p.write_text(json.dumps({'images':cached}));analyze(p,diagnostic);p.unlink()
        independent=json.loads((diagnostic/'analysis.json').read_text())
        for area,counts in c['area'].items():assert (counts['ground_truth'],counts['matched'])==(independent['area'][area]['ground_truth'],independent['area'][area]['true_positive'])
        assert c['false_positives_conf025_iou05']==independent['overall']['false_positive']
        checks.append({'condition':c['name'],'original_GT_and_input_hashes':True,'atomic_per_image_matches_aggregate':True,'AP_recomputed_from_statistics':True,'independent_confidence_order_error_analyzer_matches_area_recall_and_FP':True,'all_1644_times_verified':True})
        times[c['name']]=means
        del records,cached
    a,b=result['cells'];ratio=b['pipeline_mean_seconds']/a['pipeline_mean_seconds'];paired=np.array(times['full960'])/np.array(times['full640'])
    np.testing.assert_allclose(paired,result['advancement_gate']['full960']['paired_image_latency_ratios'],atol=1e-12)
    metrics={'delta_mAP50-95':b['mAP50-95']-a['mAP50-95'],'mean_pipeline_latency_ratio':ratio,'paired_image_ratio_median':float(np.median(paired)),'paired_image_ratio_p90':float(np.quantile(paired,.9)),'small_recall_delta':b['area']['small']['recall']-a['area']['small']['recall'],'large_recall_delta':b['area']['large']['recall']-a['area']['large']['recall']}
    missed={}
    for condition in ['full640','full960']:
        errors=json.loads((DEST/(condition+'-diagnostic/image-errors.json')).read_text());missed[condition]={}
        for image in errors:missed[condition][image['image']]=Counter((g['class'],tuple(g['box'])) for g in image['missed'] if (g['box'][2]-g['box'][0])*(g['box'][3]-g['box'][1])>=9216)
    losses=rescues=0;transitions=[]
    for image in sorted(set(missed['full640'])|set(missed['full960'])):
        old=missed['full640'].get(image,Counter());new=missed['full960'].get(image,Counter());lost=sum((new-old).values());gained=sum((old-new).values());losses+=lost;rescues+=gained
        if lost or gained:transitions.append({'image':image,'newly_missed_large_count':lost,'newly_matched_large_count':gained})
    assert losses-rescues==a['area']['large']['matched']-b['area']['large']['matched']
    transition_report={'definition':'Paired large-GT missed-status transitions at confidence0.25/IoU0.5; class+original-box multiset preserves duplicate annotation counts','newly_missed_at960':losses,'newly_matched_at960':rescues,'net_fewer_matches_at960':losses-rescues,'image_transitions':transitions}
    (DEST/'large-object-transitions.json').write_text(json.dumps(transition_report,indent=2)+'\n')
    verification={'passed':True,'checks':checks,'validation_images':548,'filename_prefix_groups':len(group_gt),'model_inference_calls':0,'metrics':metrics,'control_sha256':hashlib.sha256((OUT/'control.json').read_bytes()).hexdigest()}
    (DEST/'verification.json').write_text(json.dumps(verification,indent=2)+'\n');(DEST/'results.json').write_bytes((OUT/'result.json').read_bytes())
    fig,axes=plt.subplots(1,2,figsize=(10,4));x=np.arange(2)
    axes[0].bar(x,[a['mAP50-95'],b['mAP50-95']],color=['#48627c','#298779']);axes[0].set_xticks(x,['640','960']);axes[0].set_ylabel('Converted-label mAP50–95');axes[0].set_xlabel('Inference resolution');axes[0].grid(axis='y',alpha=.2)
    axes[1].hist(paired,bins=30,color='#568eac',edgecolor='white');axes[1].axvline(ratio,color='#9b586c',linestyle='--',label=f'Aggregate mean cost ratio {ratio:.2f}×');axes[1].set_xlabel('Per-image mean latency ratio: 960 / 640');axes[1].set_ylabel('Validation images');axes[1].legend(fontsize=8)
    fig.suptitle('Paired 548-image validation follow-up — reused development data');fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(DEST/('spatial-confirmation.'+ext),dpi=160)
    lines=['# Full-validation spatial-detail follow-up — October 15, 2026','',f"The frozen 960-pixel setting changes converted-label validation mAP50–95 by **{metrics['delta_mAP50-95']:+.5f}** at **{ratio:.2f}×** the mean complete-pipeline latency of 640. This quantifies the pilot-selected setting over all 548 validation images. It is exploratory development evidence, not an independent final confirmation.",'','| Fixed setting | mAP50 | mAP50–95 | Small recall | Large recall | Mean ms/image | Median ms/image |','|---|---:|---:|---:|---:|---:|---:|']
    for c in result['cells']:lines.append(f"| {c['name']} | {c['mAP50']:.5f} | {c['mAP50-95']:.5f} | {c['area']['small']['recall']:.3%} | {c['area']['large']['recall']:.3%} | {c['pipeline_mean_seconds']*1000:.2f} | {c['pipeline_median_seconds']*1000:.2f} |")
    lines+=['','![Quality and paired latency](spatial-confirmation.png)','',f"Small-object support is {a['area']['small']['ground_truth']} boxes; large-object support is {a['area']['large']['ground_truth']}. Small recall changes {metrics['small_recall_delta']*100:+.2f} percentage points; large recall changes {metrics['large_recall_delta']*100:+.2f}. Size recall uses confidence .25, same-class IoU .50 and original-pixel area thresholds. Per-class AP/support and false positives are retained in results.json and the independent diagnostics. These are not official size-specific AP scores.",'',f"False positives per image at confidence .25 increase from {a['false_positives_per_image']:.2f} to {b['false_positives_per_image']:.2f}. Paired large-object diagnostics identify {losses} newly missed objects and {rescues} newly matched objects: {losses-rescues} fewer matches net. The large-recall drop narrowly satisfies the prespecified descriptive two-point tolerance; it does not establish noninferiority. [Paired large-object transitions](large-object-transitions.json).",'',
'The checkpoint, conditions and settings were frozen from the separately verified 32-prefix pilot before this follow-up. No new choice is made from these results. Both conditions use the same epoch-20 weights, square preprocessing, batch1, CPU2, confidence .001, class-aware NMS .7 and actual per-view/final cap 902. Each image has three measured passes per condition, alternating order. Six warmup and 3,288 measured predictions total 3,294 explicit calls. The first measured pass supplies quality caches; all timings remain recorded. The complete pipeline includes image decode and preprocessing through final NMS; cache export and metric calculation are excluded. Each image receipt was committed atomically, then final aggregates written once.','',f"The worker completed in {control['wall_seconds']:.2f}s, peak sampled RSS {control['peak_tree_rss_bytes']/1e6:.1f}MB, within its 600-second/3GB ceiling and charged to the shared ledger. Paired and four-condition real E2E passed first. Independent cached verification checks all source hashes, original labels, per-image/aggregate consistency, AP statistics, area recalls/false positives and all 1,644 timings per condition.",'','The 548 images include all 32 pilot images and historically exposed validation cases. Filename prefixes provide 76 grouping proxies, not verified independent scenes. No unclustered box/image significance claim is made. Converted labels omit ignored/others and differ from official VisDrone challenge evaluation. No test-dev was reopened, no detector was trained or downloaded, and no SOTA claim follows. Historical batch2 rectangular validation metrics are not interchangeable with this controlled square batch1 comparison.','','Next: retain 960 as the measured development tradeoff, document failure cases, and prioritize the planned time-series references. Do not open another blind resolution/tile grid or choose a new setting from these outcomes. Fresh external/source-held-out evaluation requires a separately frozen protocol; existing final receipts stay intact.','','[Frozen follow-up](../../docs/spatial-confirmation.md) · [Pilot and selection](../spatial-detail-20261015/summary.md) · [Verification](verification.json) · [All metrics](results.json) · [Raw receipts](../../outputs/spatial-confirm-20261015/). Recreate from caches with `.venv/bin/python -B report_spatial_confirm.py`.']
    (DEST/'summary.md').write_text('\n'.join(lines)+'\n');print(json.dumps({'verified':True,'report':str(DEST/'summary.md'),'metrics':metrics}))


if __name__=='__main__':main()
