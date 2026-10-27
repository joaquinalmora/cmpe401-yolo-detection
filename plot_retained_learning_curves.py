"""Plot a retained pair of 20-epoch histories into fresh output; never loads models."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    choice=parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--history-receipt',type=Path,help='Saved complete loss-history receipt')
    choice.add_argument('--csv640',type=Path,help='640-run CSV; requires --csv320')
    parser.add_argument('--csv320',type=Path)
    parser.add_argument('--output',type=Path,required=True,help='Fresh directory under this checkout outputs')
    args=parser.parse_args();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'outputs'):
        parser.error('Use a fresh project outputs directory')
    if args.history_receipt:
        if args.csv320:parser.error('Choose the retained receipt or both CSVs')
        source=args.history_receipt.resolve();saved=json.loads(source.read_text())
        if len(saved['runs'])!=2 or {r['resolution'] for r in saved['runs']}!={640,320}:
            parser.error('Receipt must contain one 640 and one 320 history')
        runs=[{'resolution':r['resolution'],'history':r['history'],'original_source_csv_sha256':r['source_sha256']} for r in saved['runs']]
        inputs=[{'path':str(source),'sha256':digest(source)}]
    else:
        if not args.csv320:parser.error('--csv640 requires --csv320')
        runs=[];inputs=[]
        for resolution,path in [(640,args.csv640.resolve()),(320,args.csv320.resolve())]:
            with path.open() as stream:
                history=[{key:float(value) for key,value in row.items()} for row in csv.DictReader(stream)]
            runs.append({'resolution':resolution,'history':history,'original_source_csv_sha256':digest(path)})
            inputs.append({'path':str(path),'sha256':digest(path)})
    for run in runs:
        rows=run['history']
        if [row['epoch'] for row in rows]!=list(range(1,21)):
            parser.error('Expected exactly ordered epochs 1 through 20 for each run')
        for row in rows:
            for key in [f'{phase}/{loss}_loss' for phase in ('train','val') for loss in ('box','cls','dfl')]:
                if key not in row:parser.error('Missing required loss column: '+key)
            if not all(math.isfinite(v) for v in row.values()):parser.error('Nonfinite history value')
    out.mkdir(parents=True)
    os.environ.update(MPLCONFIGDIR=str(out/'mplconfig'),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for run in runs:
        rows=run['history'];resolution=run['resolution']
        fig,axes=plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
        for axis,key,title in zip(axes,('box','cls','dfl'),('Box regression','Classification','Distribution focal loss'),strict=True):
            for phase,label,color in [('train','Training','#244c70'),('val','Validation','#c0642d')]:
                axis.plot([r['epoch'] for r in rows],[r[f'{phase}/{key}_loss'] for r in rows],label=label,color=color,linewidth=2)
            axis.set(title=title,xlabel='Epoch',ylabel='Logged loss',xticks=[1,5,10,15,20]);axis.grid(alpha=.2);axis.spines[['top','right']].set_visible(False)
        axes[0].legend(frameon=False);fig.suptitle(f'YOLO11n - {resolution}px - all 20 epochs',fontsize=14)
        run['epochs']=20;run['figures']=[]
        for suffix in ('png','svg'):
            path=out/f'loss-history-{resolution}.{suffix}';fig.savefig(path,dpi=170)
            run['figures'].append({'path':path.name,'sha256':digest(path)})
        plt.close(fig)
    for source in inputs:assert digest(Path(source['path']))==source['sha256'],'Input changed during plotting'
    assert not any(name in sys.modules for name in ('torch','tensorflow','ultralytics')),'Unexpected model import'
    receipt={'status':'complete','source':'Retained histories only; no training or inference','models_loaded':0,'inputs':inputs,'runs':runs,'plotter_sha256':digest(Path(__file__))}
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(out/'receipt.json')


if __name__=='__main__':main()
