
import json
import os

import numpy as np
import torch


def _stats(t):
    t = t.detach().float()
    q = torch.quantile(t, torch.tensor([0.01, 0.5, 0.99], device=t.device)) if t.numel() <= 16_000_000 else None
    out = {'mean': t.mean().item(), 'std': t.std().item(), 'min': t.min().item(), 'max': t.max().item()}
    if q is not None:
        out.update({'p01': q[0].item(), 'p50': q[1].item(), 'p99': q[2].item()})
    return out


def log_epoch(out_dir, epoch, seconds, criterion):
    rec = {'epoch': epoch + 1, 'seconds': round(seconds, 1)}
    if torch.cuda.is_available():
        rec['peak_mem_gb'] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    arrays = {}
    for name in ('tau_I', 'tau_T'):
        if hasattr(criterion, name):
            v = getattr(criterion, name)
            rec[name] = _stats(v)
            arrays[name] = v.detach().cpu().numpy()
    zeta = getattr(criterion, 'zeta', None)
    if zeta is not None:
        for name in ('zeta_I', 'zeta_T'):
            v = getattr(zeta, name)
            rec[name] = _stats(v)
            arrays[name] = v.detach().cpu().numpy()
        rec['zeta_lr_this_epoch'] = zeta.lr_at(epoch, getattr(criterion, '_max_epoch', 30))
    for name in ('xi_I', 'xi_T'):
        if hasattr(criterion, name):
            rec[name] = float(getattr(criterion, name))
    with open(os.path.join(out_dir, 'telemetry.jsonl'), 'a') as f:
        f.write(json.dumps(rec) + '\n')
    if arrays:
        os.makedirs(os.path.join(out_dir, 'state'), exist_ok=True)
        np.savez_compressed(os.path.join(out_dir, 'state', f'epoch_{epoch + 1:02d}.npz'), **arrays)
