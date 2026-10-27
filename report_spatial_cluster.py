"""Verify and render cached paired-prefix uncertainty, without model execution."""
import argparse
import json
from pathlib import Path
import os
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
import numpy as np
from spatial_cluster_uncertainty import ROOT,sha,verify,write,contrasts,bootstrap,COLUMNS


def report(output):
    cfg=json.loads((output/'config.json').read_text());result=json.loads((output/'result.json').read_text());control=json.loads((output/'control.json').read_text());assert control['status']==result['status']=='complete' and not result['qa'];assert control['config_sha256']==sha(output/'config.json');assert sha(cfg['freeze'])==cfg['freeze_sha256'];verify(cfg['source_sha256']);verify(cfg['input_sha256'])
    assert sha(output/'cluster-totals.json')==result['cluster_totals_sha256'] and sha(output/'cluster-totals.npz')==result['cluster_npz_sha256']
    groups=json.loads((output/'cluster-totals.json').read_text());table=np.array(groups['totals']);assert groups['columns']==COLUMNS and len(groups['groups'])==76
    with np.load(output/'cluster-totals.npz') as data:np.testing.assert_array_equal(data['table'],table);assert data['groups'].tolist()==groups['groups']
    point={k:float(v) for k,v in contrasts(table.sum(0)).items()};assert point==result['point'];intervals,draw_sha=bootstrap(table,result['replicates'],result['seed']);assert intervals==result['bootstrap'] and draw_sha==result['draw_sha256']
    loo=contrasts(table.sum(0)[None,:]-table)
    for key,rows in result['leave_one_prefix_out'].items():
        values=loo[key]
        for saved,value in zip(rows['all_exclusions'],values,strict=True):assert saved['value']==(float(value) if np.isfinite(value) else None)
    dest=ROOT/'reports/spatial-cluster-20261015';dest.mkdir(exist_ok=True)
    write(dest/'results.json',result);write(dest/'verification.json',{'passed':True,'no_model_execution':True,'input_and_analysis_hashes_verified':True,'paired_seed_draw_sha256':draw_sha,'cluster_table_and_point_recomputed':True,'all_bootstrap_and_LOO_recomputed':True,'result_sha256':sha(output/'result.json'),'config_sha256':sha(output/'config.json'),'report_source_sha256':sha(Path(__file__)),'supervised_wall_seconds':control['wall_seconds'],'peak_tree_rss_bytes':control['peak_tree_rss_bytes']})
    labels={'small_recall_delta':'Small recall change (pp)','large_recall_delta':'Large recall change (pp)','FP_per_image_delta':'FP per image change','latency_ratio':'960 / 640 mean latency'}
    def fmt(key,v):return f'{100*v:+.2f}' if 'recall' in key else f'{v:+.3f}' if key=='FP_per_image_delta' else f'{v:.3f}x'
    lines=['# Cached filename-prefix uncertainty','',f"All548paired exposed validation images,76filename-prefix proxies. Post-hoc exploratory10000paired cluster resamples/seed422, conditional on the fixed checkpoint/caches/recorded timings. No new inference or selection.",'','| Contrast | Point | Percentile95% interval | Undefined replicates | Leave-one-prefix-out range |','| --- | ---: | ---: | ---: | ---: |']
    for key,value in point.items():
        bs=intervals[key];lo,hi=bs['interval95'];leave=result['leave_one_prefix_out'][key];lines.append(f"| {labels[key]} | {fmt(key,value)} | [{fmt(key,lo)}, {fmt(key,hi)}] | {bs['undefined_replicates']} | [{fmt(key,leave['min'])}, {fmt(key,leave['max'])}] |")
    lines+=['','Recall uses confidence≥0.25/same-classIoU≥0.5, small originalpixelarea<1024 and large≥9216. Pooled object counts are resampled inside intact pairedprefixes; each latency statistic is a ratio of sums of per-image means of the three recorded repetitions. No macro-averaged group recalls or per-image ratios. Undefined zero-support replicates are counted without redrawing.','', 'Before computing intervals the analysis exactly reproduced small6199→8478/26586, large886→867/1068, FP7631→9197 and latencyratio1.9888766678. Full leave-one-prefix-out values and extrema are in results.json.','','The original−2percentagepoint large-recall tolerance and4xlatency ceiling remain contextual engineering thresholds. This post-hoc analysis is not a formal noninferiority test, independent confirmation, AP uncertainty or run-to-run latency uncertainty. Prefixes are unverified scene proxies. Converted labels omit official ignored/other handling; these are not official VisDrone challenge metrics. No test-dev access, new checkpoint, newresolution or retuning follows.','',f"Supervised cached-analysiswall{control['wall_seconds']:.2f}s, sampledpeak{control['peak_tree_rss_bytes']/1e9:.3f}GB, charged to unchanged sharedbudget. Existing model results remain intact.",'','[Frozen protocol](../../docs/spatial-cluster-uncertainty.md) · [All outcomes](results.json) · [Cached verification](verification.json) · [Original full-validation report](../spatial-confirm-20261015/summary.md).']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(11,3.6));colors=['#298779','#b46850']
    for ax,key,color in zip(axes[:2],['small_recall_delta','large_recall_delta'],colors,strict=True):
        value=100*point[key];lo,hi=np.array(intervals[key]['interval95'])*100;ax.errorbar(value,0,xerr=[[value-lo],[hi-value]],fmt='o',capsize=6,color=color);ax.axvline(0,color='#737d85',lw=1);ax.set(xlabel='960 minus640 recall (pp)',title=labels[key].split(' change')[0],yticks=[]);ax.grid(axis='x',alpha=.2)
    axes[1].axvline(-2,color='#b68d45',linestyle='--',label='Earlier−2pp tolerance');axes[1].legend(fontsize=7,loc='lower left')
    key='latency_ratio';value=point[key];lo,hi=intervals[key]['interval95'];axes[2].errorbar(value,0,xerr=[[value-lo],[hi-value]],fmt='o',capsize=6,color='#48627c');axes[2].axvline(1,color='#737d85',lw=1);axes[2].set(xlabel='Ratio of mean pipeline times',title='Recorded latency',yticks=[]);axes[2].grid(axis='x',alpha=.2)
    fig.suptitle('Post-hoc prefix-proxy composition uncertainty; fixed exposed validation');fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(dest/('prefix-intervals.'+ext),dpi=160)
    plt.close(fig);lines+=['','![Prefix-proxy percentile intervals](prefix-intervals.png)'];(dest/'summary.md').write_text('\n'.join(lines)+'\n');print(json.dumps({'report':str(dest/'summary.md'),'point':point,'bootstrap':intervals}));return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args();report(args.output.resolve())
