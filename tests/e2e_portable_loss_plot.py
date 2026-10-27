"""Relocated plotting E2E, written before implementation.
Failures: fixed ignored CSV paths; overwrite historical figures; dropped/misaligned
rows; nonfinite losses; model imports; accepting incomplete paired histories.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv,hashlib,json,os,shutil,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];SCRIPT=ROOT/'plot_retained_learning_curves.py'
assert SCRIPT.is_file(),'Missing portable retained-loss CLI'
with TemporaryDirectory(prefix='cmpe401-loss-relocation-') as temp:
 p=Path(temp)/'source checkout';p.mkdir();shutil.copy2(SCRIPT,p/SCRIPT.name)
 columns=['epoch',*[f'{phase}/{key}_loss' for phase in ('train','val') for key in ('box','cls','dfl')]];histories={};files={}
 for resolution in (640,320):
  file=p/f'new run {resolution}.csv';files[resolution]=file
  with file.open('w',newline='') as stream:
   writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
   for epoch in range(1,21):writer.writerow(dict(epoch=epoch,**{key:resolution/100+epoch/1000+idx for idx,key in enumerate(columns[1:])}))
  with file.open() as stream:histories[resolution]=[{k:float(v) for k,v in row.items()} for row in csv.DictReader(stream)]
 receipt=p/'saved-history.json';receipt.write_text(json.dumps({'runs':[{'resolution':n,'epochs':20,'history':histories[n],'source_sha256':hashlib.sha256(files[n].read_bytes()).hexdigest()} for n in (640,320)]}))
 before={f:f.read_bytes() for f in [receipt,*files.values()]}
 env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
 def run(name,*args):return subprocess.run([sys.executable,'-B',str(p/SCRIPT.name),'--output',str(p/'outputs'/name),*map(str,args)],cwd=p,env=env,capture_output=True,text=True,timeout=30)
 for name,args in [('from-csv',('--csv640',files[640],'--csv320',files[320])),('from-receipt',('--history-receipt',receipt))]:
  result=run(name,*args);assert result.returncode==0,result.stdout+result.stderr
  out=p/'outputs'/name;got=json.loads((out/'receipt.json').read_text());assert got['status']=='complete' and got['models_loaded']==0
  for row in got['runs']:
   assert row['history']==histories[row['resolution']] and row['epochs']==20
   for ext in ('png','svg'):assert (out/f'loss-history-{row["resolution"]}.{ext}').stat().st_size>500
  saved=(out/'receipt.json').read_bytes();assert run(name,*args).returncode!=0 and (out/'receipt.json').read_bytes()==saved
 for f,body in before.items():assert f.read_bytes()==body
 bad=json.loads(receipt.read_text());bad['runs'][1]['history'].pop();badfile=p/'partial.json';badfile.write_text(json.dumps(bad));result=run('partial','--history-receipt',badfile);assert result.returncode!=0 and not (p/'outputs/partial').exists()
 bad=json.loads(receipt.read_text());bad['runs'][0]['history'][0]['train/box_loss']=float('nan');badfile.write_text(json.dumps(bad));result=run('nonfinite','--history-receipt',badfile);assert result.returncode!=0 and not (p/'outputs/nonfinite').exists()
 evidence={'passed':True,'relocated_source_only':True,'new_CSV_paths_and_retained_receipt_supported':True,'all_20_rows_and_losses_exact':True,'both_resolution_figures_rendered':True,'historical_input_bytes_unchanged':True,'existing_output_refused':True,'incomplete_and_nonfinite_histories_refused_before_output':True,'real_training_or_inference':False,'script_sha256':hashlib.sha256(SCRIPT.read_bytes()).hexdigest()}
path=ROOT/'reports/portable-loss-plot-e2e-20261017.json';path.write_text(json.dumps(evidence,indent=2)+'\n');print(path)
