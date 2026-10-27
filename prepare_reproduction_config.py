"""Prepare separate relocated recipes without editing historical YAML or training."""
import argparse,hashlib,json
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parent


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--output',type=Path,required=True,help='Fresh directory under project outputs')
 parser.add_argument('--data-root',type=Path,default=ROOT/'data/VisDrone')
 args=parser.parse_args();out=args.output.resolve();data_root=args.data_root.resolve()
 if out.exists() or not out.is_relative_to(ROOT/'outputs'):parser.error('Use a fresh project outputs directory')
 source=ROOT/'data/visdrone.yaml';data=yaml.safe_load(source.read_text())
 for split in ('train','val'):
  if not (data_root/data[split]).is_dir():parser.error(f'Missing prepared {split} images under {data_root}')
 dataset={'path':str(data_root),'train':data['train'],'val':data['val'],'names':data['names']}
 recipes={name:yaml.safe_load((ROOT/'configs'/f'{name}.yaml').read_text()) for name in ('baseline','resolution320')}
 sources=[source,*[ROOT/'configs'/f'{name}.yaml' for name in recipes]]
 before={str(path.relative_to(ROOT)):digest(path) for path in sources}
 out.mkdir(parents=True)
 (out/'data.yaml').write_text(yaml.safe_dump(dataset,sort_keys=False))
 for name,recipe in recipes.items():
  recipe['data']=str(out/'data.yaml');(out/f'{name}.yaml').write_text(yaml.safe_dump(recipe,sort_keys=False))
 assert before=={str(path.relative_to(ROOT)):digest(path) for path in sources},'Historical configuration changed'
 receipt={'status':'complete','script_sha256':digest(Path(__file__)),'source_hashes':before,'data_root':str(data_root),'generated_hashes':{path.name:digest(path) for path in sorted(out.glob('*.yaml'))},'only_recipe_data_pointer_changed':True,'historical_inputs_unchanged':True,'models_loaded':0,'training_started':False,'test_dev_included':False,'dataset_content_verified':False}
 (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(out/'receipt.json')


if __name__=='__main__':main()
