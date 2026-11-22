#!/usr/bin/env python3
"""Decode every provided training/validation image before a full assignment run."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from PIL import Image, ImageFile
from experiment import ROOT, load_config, prepare, digest


def main():
    started = time.monotonic()
    config = load_config(ROOT / 'configs/final_adamw_cosine_temp.yaml')
    args, paths, annotations, ti, vi, ii, manifest, protocol = prepare(config)
    files = [(paths['train_images'] / annotations['train_annotations'][i]['image']) for i in ti]
    files += [(paths['coco_images'] / annotations['coco_annotations'][i]['image']) for i in vi]
    files += [paths['imagenet_images'] / relative for relative, _ in manifest['imagenet_samples']]
    ImageFile.LOAD_TRUNCATED_IMAGES = True  # Same policy as professor's dataset loader.
    Image.MAX_IMAGE_PIXELS = None

    def check(path):
        try:
            with Image.open(path) as image:
                image.convert('RGB').load()
            return None
        except Exception as error:
            return dict(path=str(path), error=str(error))

    failures = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, failure in enumerate(pool.map(check, files), 1):
            if failure:
                failures.append(failure)
            if i % 10000 == 0:
                print(f'Image decode checks: {i}/{len(files)}; failures={len(failures)}', flush=True)
    report = dict(train_pairs=len(ti), coco_images=len(vi),
                  coco_captions=sum(len(a['caption']) for a in annotations['coco_annotations']),
                  imagenet_images=len(ii), imagenet_classes=len(manifest['imagenet_classes']),
                  image_decode_checks=len(files), failures=failures,
                  batches_per_epoch=manifest['training_batches_per_epoch'],
                  dropped_pairs_per_epoch=len(ti) % args.batch_size_train,
                  protocol_sha256=digest(protocol), manifest_sha256=digest(manifest),
                  assignment_pdf_sha256=hashlib.sha256((ROOT / 'CSCE_633_26F_Project-1.pdf').read_bytes()).hexdigest(),
                  notebook_sha256=hashlib.sha256((ROOT / 'references/professor_baseline.ipynb').read_bytes()).hexdigest(),
                  elapsed_seconds=time.monotonic()-started)
    out = ROOT / 'reports/full_run_audit'; out.mkdir(exist_ok=True)
    (out / 'data_check.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    if failures:
        raise RuntimeError('Image decode audit failed')


if __name__ == '__main__':
    main()
