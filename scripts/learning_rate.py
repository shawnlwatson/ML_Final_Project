"""Batch-level cosine LR, spanning the complete configured training budget."""
import math


def cosine_lr(start, end, step, total_steps):
    if not all(math.isfinite(x) and x > 0 for x in (start, end)) or end > start:
        raise ValueError('Require finite LR endpoints with 0 < end <= start')
    if total_steps < 1 or not 0 <= step < total_steps:
        raise ValueError('Step must be within the training budget')
    if total_steps == 1:
        return float(start)
    return end + (start - end) * (1 + math.cos(math.pi * step / (total_steps - 1))) / 2


def validate_batch_lr(config, args):
    settings = config.get('learning_rate')
    if settings is None:
        return
    if settings['schedule'] != 'cosine_per_batch':
        raise ValueError('learning_rate.schedule must be cosine_per_batch')
    if args.sched != 'none' or args.warmup_epochs != 0 or args.opt.lower() != 'sgd':
        raise ValueError('Batch LR currently requires SGD, sched=none, warmup_epochs=0')
    cosine_lr(args.lr, settings['end'], 0, 2)
