#!/usr/bin/env python3
"""Inspect saved checkpoints on fixed held-out examples without changing weights."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'bimodal_exps'))
os.environ.setdefault('HF_HUB_OFFLINE', '1')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', type=Path, default=ROOT / 'results/sgd_lr_short_20261119T144500Z_19058c')
    cli = parser.parse_args()
    import torch
    from torch.nn import functional as F
    from torch.utils.data import DataLoader
    from torchvision import transforms
    from PIL import Image
    from dataset.caption_dataset import re_eval_dataset
    from models.model_clip import CLIP
    from transformers import AutoTokenizer

    torch.set_num_threads(4)
    torch.backends.cudnn.enabled = False
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    state = json.loads((cli.suite / 'suite.json').read_text())
    runs = [Path(r['run_dir']) for r in state['runs']]
    reference = ROOT / 'results/archive/runs/20261119T002609Z_sgd_fixed_0p01_055f35'
    runs.append(reference)
    args = json.loads((runs[0] / 'args.json').read_text())
    transform = transforms.Compose([
        transforms.Resize((args['image_res'], args['image_res']), interpolation=Image.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ])
    output = ROOT / 'results' / ('sgd_embedding_check_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    output.mkdir()
    annotations = json.loads((runs[0] / 'coco_subset.json').read_text())[:64]
    (output / 'coco_samples.json').write_text(json.dumps(annotations))
    image_root = ROOT / 'data/mscoco_val/mscoco_val/mscoco_val2014_subset_5k'
    dataset = re_eval_dataset(str(output / 'coco_samples.json'), transform, str(image_root))
    # Diagnostic image–text pairs use each image's first caption, never training data.
    captions = [ann['caption'][0] for ann in annotations]
    images = [batch[0].cuda() for batch in DataLoader(dataset, batch_size=32, shuffle=False)]
    tokenizer = AutoTokenizer.from_pretrained(args['text_encoder'], local_files_only=True)
    # The diagnostic never calls the loss. CLIP/SogCLR have the same encoder/projection
    # state-dict keys, so a parameter-free CLIP loss avoids allocating unused EMA arrays.
    model = CLIP(image_encoder=args['image_encoder'], text_encoder=args['text_encoder'],
                 embed_dim=args['embed_dim'], init_model=True, world_size=1,
                 ita_type='clip', distributed=False).cuda()

    def stats(features):
        x = features.float()
        finite = bool(torch.isfinite(x).all())
        if not finite:
            return {'finite': False}
        gram = x @ x.T
        count = len(x)
        return {'finite': True, 'mean_feature_std': float(x.std(dim=0).mean()),
                'mean_off_diagonal_cosine': float((gram.sum() - gram.diag().sum()) / (count * (count-1))),
                'zero_rows': int((x.norm(dim=-1) == 0).sum()),
                'mean_row_norm': float(x.norm(dim=-1).mean())}

    results = []
    for run in runs:
        obj = torch.load(ROOT / 'checkpoints' / run.name / 'last.pth', map_location='cpu')
        model.load_state_dict(obj['model'], strict=True)
        del obj
        model.eval()
        record = {'run_id': run.name, 'samples': 64, 'modes': {}}
        for mode in ('saved_running_stats', 'batch_stats_diagnostic'):
            if mode == 'batch_stats_diagnostic':
                # In-memory diagnostic only; keep dropout disabled and do not save weights.
                for module in model.visual_encoder.modules():
                    if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                        module.train()
            image_amp, text_amp, image_fp32, text_fp32, image_norms = [], [], [], [], []
            with torch.no_grad(), torch.cuda.amp.autocast():
                for i, batch in enumerate(images):
                    projected = model.vision_proj(model.visual_encoder(batch))
                    image_norms.append(projected.float().norm(dim=-1))
                    image_amp.append(F.normalize(projected, dim=-1))
                    image_fp32.append(F.normalize(projected.float(), dim=-1))
                    tokens = tokenizer(captions[i*32:(i+1)*32], padding='max_length', truncation=True,
                                       max_length=30, return_tensors='pt').to('cuda')
                    hidden = model.text_encoder(tokens.input_ids, attention_mask=tokens.attention_mask).last_hidden_state[:, 0]
                    projected_text = model.text_proj(hidden)
                    text_amp.append(F.normalize(projected_text, dim=-1))
                    text_fp32.append(F.normalize(projected_text.float(), dim=-1))
            image_amp, text_amp = torch.cat(image_amp).float(), torch.cat(text_amp).float()
            sim = image_amp @ text_amp.T
            record['modes'][mode] = {'images': stats(image_amp), 'texts': stats(text_amp),
                'images_fp32_normalized': stats(torch.cat(image_fp32)),
                'texts_fp32_normalized': stats(torch.cat(text_fp32)),
                'max_image_projected_norm': float(torch.cat(image_norms).max()),
                'unique_top_texts': int(sim.argmax(dim=1).unique().numel()),
                'unique_top_images': int(sim.argmax(dim=0).unique().numel())}
        results.append(record)
        print(json.dumps(record), flush=True)
        (output / 'diagnostics.json').write_text(json.dumps(results, indent=2))
    print('Saved diagnostics:', output, flush=True)


if __name__ == '__main__':
    main()
