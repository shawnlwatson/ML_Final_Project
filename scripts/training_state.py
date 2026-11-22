"""Atomic epoch-boundary checkpoints including non-buffer SogCLR history."""
import os
import random
import numpy as np
import torch

HISTORY = ('s_I', 's_T', 'b_I', 'b_T')


def capture(model, optimizer, scheduler, scaler, generator, config, protocol_sha256,
            epoch, pending_validation, best_score, elapsed_seconds, log_offsets):
    return dict(format_version=1, model=model.state_dict(), optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict() if scheduler else None,
                scaler=scaler.state_dict() if scaler else None,
                criterion={name: getattr(model.criterion, name).detach().cpu().clone() for name in HISTORY},
                temperature=float(model.criterion.temperature),
                python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                loader_rng=generator.get_state(), config=config, protocol_sha256=protocol_sha256,
                epoch=epoch, pending_validation=pending_validation, best_score=best_score,
                elapsed_seconds=elapsed_seconds, log_offsets=log_offsets)


def atomic_save(state, path):
    temporary = path.with_suffix('.pending')
    with temporary.open('wb') as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def restore(state, model, optimizer, scheduler, scaler, generator):
    if state['format_version'] != 1:
        raise ValueError('Unsupported training checkpoint format')
    model.load_state_dict(state['model'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    if scheduler:
        scheduler.load_state_dict(state['scheduler'])
    if scaler:
        scaler.load_state_dict(state['scaler'])
    for name in HISTORY:
        getattr(model.criterion, name).copy_(state['criterion'][name])
    model.temp = state['temperature']
    model.criterion.temperature = state['temperature']
    generator.set_state(state['loader_rng'])
    random.setstate(state['python_rng'])
    np.random.set_state(state['numpy_rng'])
    torch.set_rng_state(state['torch_rng'])
    if state['cuda_rng']:
        torch.cuda.set_rng_state_all(state['cuda_rng'])
