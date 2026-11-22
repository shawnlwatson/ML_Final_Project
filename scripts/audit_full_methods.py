#!/usr/bin/env python3
"""Record the assignment/notebook/source audit and exact 30-epoch LR plan."""
import ast
import copy
import csv
import hashlib
import json
import subprocess
from experiment import ROOT, load_config, build_args, prepare, digest


def main():
    from optim import create_optimizer
    from scheduler import create_scheduler
    import torch
    baseline = 'upstream/project'
    reference_commit = subprocess.check_output(['git', 'rev-parse', baseline], cwd=ROOT, text=True).strip()
    exact_paths = [
        'bimodal_exps/models/model_clip.py', 'bimodal_exps/dataset/__init__.py',
        'bimodal_exps/dataset/caption_dataset.py', 'bimodal_exps/dataset/randaugment.py',
        'bimodal_exps/dataset/utils.py', 'bimodal_exps/zeroshot_transfer/classes.py',
        'bimodal_exps/scheduler/cosine_lr.py', 'bimodal_exps/scheduler/scheduler.py',
    ]
    checked = {}
    for name in exact_paths:
        original = subprocess.check_output(['git', 'show', f'{baseline}:{name}'], cwd=ROOT)
        current = (ROOT / name).read_bytes()
        if original != current:
            raise ValueError(f'Prescribed source changed: {name}')
        checked[name] = hashlib.sha256(current).hexdigest()
    original = ast.parse(subprocess.check_output(['git', 'show', baseline + ':bimodal_exps/models/losses.py'], cwd=ROOT, text=True))
    current = ast.parse((ROOT / 'bimodal_exps/models/losses.py').read_text())

    def sogclr_forward(tree):
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'SogCLR_Loss')
        return next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'forward')

    before, after = sogclr_forward(original), copy.deepcopy(sogclr_forward(current))
    after.decorator_list = []
    after.body = after.body[3:]  # Documented FP32 casts and finite-feature check only.
    if ast.dump(before) != ast.dump(after):
        raise ValueError('SogCLR formula differs beyond audited FP32 precision guard')
    output = ROOT / 'reports/full_run_audit'; output.mkdir(exist_ok=True)
    configurations, lr_rows = {}, []
    for name in ('final_adamw_cosine_temp.yaml', 'final_sgd_cosine_temp.yaml'):
        config = load_config(ROOT / 'configs' / name)
        args, _, _, ti, vi, ii, manifest, protocol = prepare(config)
        optimizer = create_optimizer(args, torch.nn.Linear(2, 2))
        scheduler, _ = create_scheduler(args, optimizer)
        for epoch in range(30):
            lr_rows.append(dict(optimizer=args.opt, epoch=epoch+1, lr_start=optimizer.param_groups[0]['lr'],
                                note='First epoch: original warmup steps after batches 1,101,201,301,401,501' if epoch == 0 else ''))
            if epoch == 0:
                for tick in range(6):
                    scheduler.step(tick)
            scheduler.step(epoch + args.warmup_epochs + 1)
        configurations[name] = dict(config=config, args=vars(args), manifest_sha256=digest(manifest),
                                    protocol_sha256=digest(protocol), train_pairs=len(ti),
                                    coco_images=len(vi), imagenet_images=len(ii))
    with (output / 'epoch_lr_plan.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(lr_rows[0])); writer.writeheader(); writer.writerows(lr_rows)
    notebook = json.loads((ROOT / 'references/professor_baseline.ipynb').read_text())
    commands = [''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code']
    audit = dict(reference_commit=reference_commit, exact_source_checks=checked,
                 sogclr_formula_ast_matches=True, professor_notebook_commands=commands,
                 configurations=configurations, intentional_differences=[
                     'Cosine global temperature 0.03 to 0.005 across 23,430 attempted batches; retain EMA history.',
                     'SGD uses Nesterov momentum 0.9 and initial LR 0.01; AdamW uses notebook default 0.0002.',
                     'SogCLR estimator in FP32 under AMP; same formula and gamma 0.8.',
                     'Native CUDA convolution and gradient checkpointing for this 6 GiB GPU.',
                     'Checkpoint replay restores BatchNorm buffers to prevent duplicate running-stat updates.',
                     'Evaluation batches reduced to 32 for memory; all validation examples, original 80 prompts, FP32 evaluation.',
                     'Full training-state snapshots before and after each epoch validation; original-compatible model-only snapshots also saved.',
                 ],
                 loader_policy='Professor drop_last=True retained: 781 batches, 99,968 presentations per epoch, 32 shuffled pairs dropped.',
                 evaluation='Provided full validation only; hidden testing datasets not released.',
                 warmup_policy='Original implementation retained: warmup ticks within epoch 1 and epoch-end scheduler.step(epoch+5+1). Last five epochs use LR floor.')
    (output / 'methods_check.json').write_text(json.dumps(audit, indent=2))
    print('Method/source audit passed; resolved configs and exact LR plan saved in', output)


if __name__ == '__main__':
    main()
