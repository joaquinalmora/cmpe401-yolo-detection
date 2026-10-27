"""One paired full-validation follow-up, fixed by the verified spatial pilot."""
import argparse,json,sys
from pathlib import Path
from spatial_detail import ROOT,COURSE,CHECKPOINT_SHA,sha,save,worker
PILOT=ROOT/'outputs/spatial-detail-20261015'
VERIFY=ROOT/'reports/spatial-detail-20261015/verification.json'


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--qa',action='store_true');p.add_argument('--worker',action='store_true');p.add_argument('--stop-at',type=float);args=p.parse_args();out=args.output.resolve()
    if args.worker:
        cfg=json.loads((out/'config.json').read_text());selected=cfg['selected_from_pilot']
        assert sha(PILOT/'result.json')==cfg['pilot_result_sha256'] and sha(VERIFY)==cfg['pilot_verification_sha256']
        worker(out,args.stop_at,conditions=('full640',selected),sample_scope='paired all548 validation follow-up' if not cfg['qa'] else 'two-image paired QA')
        r=json.loads((out/'result.json').read_text());r.pop('chosen_for_full_validation',None);r['frozen_selected_condition']=selected;r['new_selection_permitted']=False;r['confirmation_is_development_only']=True
        r['caveat']='Paired all548 exposed validation follow-up to a selected32image pilot; not independent confirmation, official VisDrone scoring or final test-dev. Converted labels omit ignored/others. No next condition may be chosen from these results.'
        save(out/'result.json',r);return
    result=json.loads((PILOT/'result.json').read_text());control=json.loads((PILOT/'control.json').read_text());verification=json.loads(VERIFY.read_text())
    assert result['status']==control['status']=='complete' and verification['passed']
    selected=result['chosen_for_full_validation'];assert selected==verification['chosen']=='full960'
    assert result['advancement_gate'][selected]['advance'] and result['checkpoint_sha256']==CHECKPOINT_SHA
    data=ROOT/('data/smoke' if args.qa else 'data/VisDrone');images=sorted((data/'images/val').glob('*.jpg'));assert len(images)==(4 if args.qa else 548)
    if args.qa:images=images[:2]
    identity=[]
    for image in images:
        label=data/'labels/val'/(image.stem+'.txt');assert label.is_file()
        identity.append({'image':image.name,'group':image.name.split('_')[0],'path':str(image),'label':str(label),'image_sha256':sha(image),'label_sha256':sha(label)})
    sources=[Path(__file__).resolve(),ROOT/'spatial_detail.py',ROOT/'docs/spatial-confirmation.md',COURSE/'research_stage.py',COURSE/'time-series-benchmark/scripts/run_weather.py',COURSE/'time-series-benchmark/scripts/run_forda_study_queue.py']
    recipe={'worker_script':str(Path(__file__).resolve()),'qa':args.qa,'source_sha256':{str(p):sha(p) for p in sources},'checkpoint_sha256':CHECKPOINT_SHA,'images':identity,'selected_from_pilot':selected,'pilot_result_sha256':sha(PILOT/'result.json'),'pilot_control_sha256':sha(PILOT/'control.json'),'pilot_verification_sha256':sha(VERIFY),'repetitions':3,'warmups_per_condition':3,'conditions':['full640',selected],'purpose':'Freeze selected spatial-detail recipe and quantify on all548 exposed validation images; no new independent or official final claim','further_model_selection':False,'resource_cap_seconds':600}
    sys.path.insert(0,str(COURSE));from research_stage import run_stage
    try:r=run_stage(out,recipe,150 if args.qa else 600,ROOT/'.venv/bin/python')
    except (ValueError,RuntimeError) as error:p.error(str(error))
    snapshots={}
    for path in sources:
        dest=out/'code-snapshot'/path.relative_to(COURSE);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(path.read_bytes());snapshots[str(path)]=sha(dest)
    save(out/'source-snapshot.json',snapshots);print(json.dumps(r,indent=2))
    if r['status']!='complete':raise SystemExit(1)


if __name__=='__main__':main()
