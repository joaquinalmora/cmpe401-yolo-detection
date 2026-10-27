"""Relocated config E2E, written before implementation.
Failures: historical YAML overwritten; wrong moved root; recipe drift; test-dev
leaks into training; missing local splits; existing output overwritten.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib,json,shutil,subprocess,sys
import yaml
ROOT=Path(__file__).resolve().parents[1];SCRIPT=ROOT/'prepare_reproduction_config.py'
assert SCRIPT.is_file(),'Missing isolated reproduction-config command'
with TemporaryDirectory(prefix='cmpe401-yolo-relocation-') as folder:
 p=Path(folder)/'moved checkout';p.mkdir();shutil.copy2(SCRIPT,p/SCRIPT.name)
 for name in ('configs','data'):shutil.copytree(ROOT/name,p/name,ignore=shutil.ignore_patterns('VisDrone','*.zip','*.pt')) if name=='configs' else (p/name).mkdir()
 shutil.copy2(ROOT/'data/visdrone.yaml',p/'data/visdrone.yaml')
 data=p/'data/VisDrone'
 for split in ('train','val'):(data/'images'/split).mkdir(parents=True)
 old={x:x.read_bytes() for x in [p/'data/visdrone.yaml',*sorted((p/'configs').glob('*.yaml'))]}
 def run(name):return subprocess.run([sys.executable,'-B',str(p/SCRIPT.name),'--output',str(p/'outputs'/name)],cwd=p,capture_output=True,text=True,timeout=15)
 result=run('fresh');assert result.returncode==0,result.stdout+result.stderr
 out=p/'outputs/fresh';dataset=yaml.safe_load((out/'data.yaml').read_text());assert dataset['path']==str(data.resolve()) and 'test' not in dataset and 'download' not in dataset
 for name in ('baseline','resolution320'):
  original=yaml.safe_load((p/'configs'/f'{name}.yaml').read_text());new=yaml.safe_load((out/f'{name}.yaml').read_text());assert new.pop('data')==str((out/'data.yaml').resolve());original.pop('data');assert original==new
 for path,body in old.items():assert path.read_bytes()==body
 saved=(out/'receipt.json').read_bytes();assert run('fresh').returncode!=0 and (out/'receipt.json').read_bytes()==saved
 (data/'images/val').rmdir();result=run('missing');assert result.returncode!=0 and not (p/'outputs/missing').exists()
 receipt={'passed':True,'relocated_checkout_with_spaces':True,'historical_inputs_unchanged':True,'only_config_data_pointer_changed':True,'test_dev_excluded':True,'existing_output_refused':True,'missing_split_refused':True,'models_loaded':0,'training_started':False,'script_sha256':hashlib.sha256(SCRIPT.read_bytes()).hexdigest()}
path=ROOT/'reports/reproduction-config-e2e-20261016.json';path.write_text(json.dumps(receipt,indent=2)+'\n');print(path)
