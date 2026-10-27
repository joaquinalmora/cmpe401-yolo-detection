"""Download, safely extract, convert and verify VisDrone2019-DET splits."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
from urllib.request import urlopen
import zipfile

from PIL import Image

ROOT = Path(__file__).resolve().parent / 'data' / 'VisDrone'
BASE_URL = 'https://github.com/ultralytics/assets/releases/download/v0.0.0'
SPLITS = {'train': ('VisDrone2019-DET-train', 6471), 'val': ('VisDrone2019-DET-val', 548), 'test': ('VisDrone2019-DET-test-dev', 1610)}
CLASSES = 10
MAX_ARCHIVE = 3 * 1024**3
MAX_EXTRACT = 4 * 1024**3
MIN_FREE = 8 * 1024**3
MAX_PROJECT = 6 * 1024**3


class DegenerateBox(ValueError):
    """Source annotation has zero width or height and cannot form a YOLO box."""


def convert_row(row: str, width: int, height: int) -> str | None:
    fields = row.strip().split(',')
    if len(fields) < 6:
        raise ValueError(f'Expected at least six annotation fields: {row!r}')
    x, y, w, h, score, category = map(int, fields[:6])
    if score == 0 or category == 0:
        return None  # ignored region / others
    if min(w, h) <= 0:
        raise DegenerateBox(f'Degenerate source box: {row!r} for {width}x{height}')
    if not 1 <= category <= CLASSES or min(x, y) < 0 or x + w > width or y + h > height:
        raise ValueError(f'Invalid box or category: {row!r} for {width}x{height}')
    return f'{category-1} {(x+w/2)/width:.6f} {(y+h/2)/height:.6f} {w/width:.6f} {h/height:.6f}'


def safe_extract(archive: Path, destination: Path, max_bytes: int) -> None:
    with zipfile.ZipFile(archive) as z:
        members = z.infolist()
        expanded = sum(m.file_size for m in members)
        if expanded > max_bytes:
            raise ValueError(f'Archive expands beyond {max_bytes} bytes: {archive}')
        for member in members:
            name = PurePosixPath(member.filename)
            if name.is_absolute() or '..' in name.parts or '\\' in member.filename or member.filename.startswith('/') or member.external_attr >> 16 & 0o170000 == 0o120000:
                raise ValueError(f'Unsafe ZIP member: {member.filename}')
        disk_check(destination, expanded)
        if project_size(destination) + expanded > MAX_PROJECT:
            raise RuntimeError('Archive extraction would exceed 6 GiB data budget')
        destination.mkdir(parents=True, exist_ok=True)
        z.extractall(destination)


def disk_check(root: Path, additional: int = 0) -> None:
    free = shutil.disk_usage(root).free
    if free - additional < MIN_FREE:
        raise RuntimeError(f'Need {additional / 1024**3:.2f} GiB plus 8 GiB reserve; only {free / 1024**3:.2f} GiB free')


def project_size(root: Path) -> int:
    seen = set()
    total = 0
    for path in root.rglob('*'):
        if path.is_file():
            stat = path.stat()
            identity = (stat.st_dev, stat.st_ino)
            if identity not in seen:
                seen.add(identity)
                total += stat.st_size
    return total


def download(url: str, target: Path) -> dict:
    if target.exists():
        return {'url': url, 'sha256': hashlib.file_digest(target.open('rb'), 'sha256').hexdigest(), 'bytes': target.stat().st_size}
    disk_check(target.parent, MAX_ARCHIVE)
    part = target.with_suffix('.part')
    try:
        with urlopen(url, timeout=60) as response, part.open('wb') as output:
            digest = hashlib.sha256()
            count = 0
            while chunk := response.read(1024 * 1024):
                count += len(chunk)
                if count > MAX_ARCHIVE or shutil.disk_usage(target.parent).free < MIN_FREE:
                    raise RuntimeError('Download exceeds size bound or 8 GiB free-space reserve')
                output.write(chunk)
                digest.update(chunk)
        part.rename(target)
        return {'url': url, 'sha256': digest.hexdigest(), 'bytes': count}
    finally:
        part.unlink(missing_ok=True)


def prepare(root: Path, selected: list[str]) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    manifest = {'source': 'Ultralytics GitHub release mirror of VisDrone2019-DET', 'source_docs': 'https://docs.ultralytics.com/datasets/detect/visdrone/', 'splits': {}}
    for split in selected:
        source, expected = SPLITS[split]
        archive = root / f'{source}.zip'
        meta = download(f'{BASE_URL}/{archive.name}', archive)
        source_dir = root / source
        if not (source_dir / 'annotations').is_dir():
            safe_extract(archive, root, MAX_EXTRACT)
        images = sorted((source_dir / 'images').glob('*.jpg'))
        annotations = sorted((source_dir / 'annotations').glob('*.txt'))
        if len(images) != expected or len(annotations) != expected:
            raise RuntimeError(f'{split} count mismatch: images={len(images)} annotations={len(annotations)} expected={expected}')
        label_dir = root / 'labels' / split
        image_dir = root / 'images' / split
        label_dir.mkdir(parents=True, exist_ok=True)
        image_dir.mkdir(parents=True, exist_ok=True)
        kept = ignored = degenerate = 0
        for image in images:
            ann = source_dir / 'annotations' / (image.stem + '.txt')
            if not ann.exists():
                raise RuntimeError(f'Missing annotation for {image}')
            link = image_dir / image.name
            if not link.exists():
                os.link(image, link)  # Same filesystem, no second image copy.
            with Image.open(image) as im:
                width, height = im.size
            lines = []
            for raw in ann.read_text().splitlines():
                if not raw.strip():
                    continue
                try:
                    converted = convert_row(raw, width, height)
                except DegenerateBox:
                    degenerate += 1
                    continue
                if converted is None:
                    ignored += 1
                else:
                    lines.append(converted)
                    kept += 1
            (label_dir / ann.name).write_text('\n'.join(lines) + ('\n' if lines else ''))
        manifest['splits'][split] = {**meta, 'images': len(images), 'labels': len(annotations), 'boxes': kept, 'ignored_regions': ignored, 'degenerate_boxes_skipped': degenerate}
        if project_size(root) > MAX_PROJECT:
            raise RuntimeError('Dataset exceeds 6 GiB project data bound')
        print(f'{split}: {len(images)} images, {kept} boxes, {ignored} ignored, {degenerate} degenerate boxes skipped; SHA256 {meta["sha256"]}', flush=True)
    (root / 'provenance.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    args = parser.parse_args()
    prepare(ROOT, args.splits)
