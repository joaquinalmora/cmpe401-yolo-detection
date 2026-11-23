"""Build the private Kaggle script kernel: embed prepare_data.py unchanged and write its metadata."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--username', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model', required=True, help='pretrained weights, e.g. yolov8s.pt')
    parser.add_argument('--imgsz', type=int, required=True)
    parser.add_argument('--slug', required=True, help='kernel name suffix, e.g. yolov8s-640')
    args = parser.parse_args()
    source = (ROOT / 'prepare_data.py').read_text()
    template = (HERE / 'train_kernel.py').read_text()
    for name, value in [('PREPARE_SOURCE', repr(source)), ('PREPARE_SHA256', repr(hashlib.sha256(source.encode()).hexdigest())),
                        ('WEIGHTS', repr(args.model)), ('IMGSZ', repr(args.imgsz))]:
        line = f'{name} = None'
        if template.count(line) != 1:
            raise SystemExit(f'Template must contain one {line!r} line')
        template = template.replace(line, f'{name} = {value}', 1)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'kernel.py').write_text(template)
    metadata = dict(id=f'{args.username}/cmpe401-{args.slug}', title=f'cmpe401-{args.slug}',
                    code_file='kernel.py', language='python', kernel_type='script', is_private=True,
                    enable_gpu=True, enable_internet=True, dataset_sources=[], competition_sources=[],
                    kernel_sources=[])
    (args.out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(args.out / 'kernel.py')


if __name__ == '__main__':
    main()
