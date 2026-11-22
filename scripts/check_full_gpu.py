#!/usr/bin/env python3
"""Short synthetic GPU verification; never starts an assignment training run."""
import gc
import json
import sys
import time
import torch
from experiment import ROOT, load_config, build_args
from checkpoint_bn import preserve_checkpoint_batchnorm


def main():
    from models.model_clip import CLIP
    from optim import create_optimizer
    from transformers import AutoTokenizer
    torch.set_num_threads(4)
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased', local_files_only=True)
    reports = []
    for name in ('final_adamw_cosine_temp.yaml', 'final_sgd_cosine_temp.yaml'):
        started = time.monotonic()
        config = load_config(ROOT / 'configs' / name)
        args = build_args(config)
        model = CLIP(image_encoder=args.image_encoder, text_encoder=args.text_encoder,
                     embed_dim=args.embed_dim, init_model=True, world_size=1,
                     ita_type='sogclr', bsz=128, distributed=False, sogclr_gamma=.8, temp=.03).cuda()
        model.visual_encoder.set_grad_checkpointing(True)
        model.text_encoder.gradient_checkpointing_enable()
        preserve_checkpoint_batchnorm(model.visual_encoder)
        optimizer = create_optimizer(args, model)
        scaler = torch.cuda.amp.GradScaler()
        inputs = tokenizer(['a synthetic verification image'] * 128, padding='max_length',
                           truncation=True, max_length=30, return_tensors='pt').to('cuda')
        ids = torch.arange(128, device='cuda')
        torch.cuda.reset_peak_memory_stats()
        model.train()
        for batch in range(2):
            optimizer.zero_grad(set_to_none=True)
            image = torch.randn(128, 3, 256, 256, device='cuda')
            with torch.cuda.amp.autocast():
                loss, _ = model(image, inputs, ids, ids, epoch=batch, max_epoch=30)
            assert torch.isfinite(loss), 'Nonfinite loss'
            scaler.scale(loss).backward()
            old_scale = scaler.get_scale()
            scaler.step(optimizer); scaler.update()
            assert scaler.get_scale() >= old_scale, 'Synthetic update skipped'
            torch.cuda.synchronize()
            print(f'{args.opt}: synthetic full-batch update {batch+1}/2; peak={torch.cuda.max_memory_allocated()/2**20:.0f} MiB', flush=True)
        train_peak = torch.cuda.max_memory_allocated() / 2**20
        optimizer.zero_grad(set_to_none=True)
        del image, loss
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model.eval()
        with torch.no_grad():
            # Exercise full retrieval buffer sizes plus FP32 inference concurrently.
            buffers = [torch.zeros(5000, 25009, device='cuda', dtype=torch.float32) for _ in range(3)]
            features = model.visual_encoder(torch.zeros(32, 3, 256, 256, device='cuda'))
            assert torch.isfinite(features).all()
            text = model.text_encoder(inputs.input_ids[:80], attention_mask=inputs.attention_mask[:80])
            assert torch.isfinite(text.last_hidden_state).all()
        validation_peak = torch.cuda.max_memory_allocated() / 2**20
        reports.append(dict(optimizer=args.opt, synthetic_updates=2, train_peak_mib=train_peak,
                            fp32_validation_stress_peak_mib=validation_peak,
                            hf_revision=model.text_encoder.config._commit_hash,
                            elapsed_seconds=time.monotonic()-started))
        del buffers, features, text, model, optimizer, scaler, inputs, ids
        gc.collect(); torch.cuda.empty_cache()
    output = ROOT / 'reports/full_run_audit'; output.mkdir(exist_ok=True)
    (output / 'gpu_check.json').write_text(json.dumps(reports, indent=2))
    print(json.dumps(reports, indent=2))


if __name__ == '__main__':
    main()
