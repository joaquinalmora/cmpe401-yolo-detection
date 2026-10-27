"""Plot retained YOLO loss histories; no model imports or new experiments."""
from pathlib import Path
import csv,hashlib,json,math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
out=ROOT/'reports/figures';out.mkdir(exist_ok=True)
receipt={'source':'20-epoch CSV histories; no training or inference','runs':[]}
for resolution in (640,320):
    path=ROOT/f'outputs/overnight-{resolution}-20261014/train/results.csv'
    rows=[{k:float(v) for k,v in row.items()} for row in csv.DictReader(path.open())]
    assert [row['epoch'] for row in rows]==list(range(1,21))
    assert all(math.isfinite(v) for row in rows for v in row.values())
    fig,axes=plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
    for axis,key,title in zip(axes,('box','cls','dfl'),('Box regression','Classification','Distribution focal loss')):
        for prefix,label,color in [('train','Training','#244c70'),('val','Validation','#c0642d')]:
            axis.plot([row['epoch'] for row in rows],[row[f'{prefix}/{key}_loss'] for row in rows],label=label,color=color,linewidth=2)
        axis.set(title=title,xlabel='Epoch',ylabel='Logged loss',xticks=[1,5,10,15,20]);axis.grid(alpha=.2);axis.spines[['top','right']].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle(f'YOLO11n · {resolution}px · all 20 epochs',fontsize=14)
    assets=[]
    for suffix in ('png','svg'):
        asset=out/f'loss-history-{resolution}-20261015.{suffix}';fig.savefig(asset,dpi=170);assets.append({'path':str(asset.relative_to(ROOT)),'sha256':hashlib.sha256(asset.read_bytes()).hexdigest()})
    plt.close(fig)
    receipt['runs'].append({'resolution':resolution,'source_csv':str(path.relative_to(ROOT)),'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'epochs':20,'history':rows,'figures':assets})
receipt['plotter_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(ROOT/'reports/loss-history-20261015-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print('Two loss figures and complete checksummed histories saved.')
