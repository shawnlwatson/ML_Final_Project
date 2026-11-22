#!/usr/bin/env python3
"""Run a recorded experiment: python scripts/experiment.py configs/baseline_dev.yaml."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
import uuid
import zipfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'bimodal_exps'))
sys.path.insert(0, str(ROOT / 'scripts'))


def merge(base, updates):
    result = copy.deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path, seen=()):
    path = Path(path).resolve()
    if path in seen:
        raise ValueError('Configuration inheritance cycle')
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise ValueError('Configuration must be a mapping')
    parent = config.pop('extends', None)
    return merge(load_config(path.parent / parent, (*seen, path)), config) if parent else config


def override(config, expression):
    key, value = expression.split('=', 1)
    keys = key.split('.')
    node = config
    for part in keys[:-1]:
        node = node[part]
    if keys[-1] not in node:
        raise ValueError(f'Unknown setting: {key}')
    node[keys[-1]] = yaml.safe_load(value)


def select_indices(total, count, seed):
    if count is None:
        return list(range(total))
    if type(count) is not int or not 0 < count <= total:
        raise ValueError(f'Subset size {count!r} must be an integer in [1, {total}]')
    return sorted(random.Random(seed).sample(range(total), count))


def data_selection_seed(config):
    value = config.get('data_seed', config['seed'])
    if type(value) is not int or not 0 <= value < 2**32:
        raise ValueError('Data selection seed must be an integer in [0, 2**32)')
    return value


def imagenet_indices(samples, classes, count, seed):
    """Round-robin stratification retains the original ImageFolder class labels."""
    if count is None:
        return list(range(len(samples)))
    select_indices(len(samples), count, seed)  # validate before slicing
    groups = [[] for _ in classes]
    for index, (_, label) in enumerate(samples):
        groups[label].append(index)
    rng = random.Random(seed)
    for group in groups:
        rng.shuffle(group)
    rng.shuffle(groups)
    ordered = [index for row in __import__('itertools').zip_longest(*groups)
               for index in row if index is not None]
    return sorted(ordered[:count])


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True).strip()


class Tee:
    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, value):
        self.console.write(value)
        self.log.write(value)
        self.log.flush()

    def flush(self):
        self.console.flush()
        self.log.flush()

    def isatty(self):
        return False


def append_json(path, value):
    with path.open('a') as stream:
        stream.write(json.dumps(value, allow_nan=False) + '\n')


def build_args(config):
    import clip
    parser = clip.get_parser()
    settings = config['training']
    argv = ['--no-distributed', '--seed', str(config['seed'])]
    actions = {a.dest: a for a in parser._actions}
    for key, value in settings.items():
        if key not in actions:
            raise ValueError(f'Unknown training setting: {key}')
        action = actions[key]
        if isinstance(action, argparse._StoreTrueAction):
            if type(value) is not bool:
                raise ValueError(f'{key} must be boolean')
            if value:
                argv.append('--' + key)
        else:
            argv.extend(['--' + key, str(value)])
    args = parser.parse_args(argv)
    args.eval_text_batch_size = config['runtime']['eval_text_batch_size']
    args.world_size = 1
    args.distributed = False
    args.gpu = 0
    return args


def prepare(config):
    import clip
    from torchvision import datasets
    from temperature import validate_schedule
    args = build_args(config)
    from learning_rate import validate_batch_lr
    validate_batch_lr(config, args)
    if args.opt.lower() == 'hyper_sgd':
        import math
        if args.sched != 'none' or args.warmup_epochs != 0:
            raise ValueError('Hypergradient SGD requires sched=none and warmup_epochs=0')
        if not all(math.isfinite(x) for x in (args.lr, args.hypergrad_lr, args.hyper_min_lr, args.hyper_max_lr)):
            raise ValueError('Hypergradient LR settings must be finite')
        if args.hypergrad_lr < 0 or not 0 < args.hyper_min_lr <= args.lr <= args.hyper_max_lr:
            raise ValueError('Invalid hypergradient rate or LR bounds')
    settings = config.get('temperature', {'schedule': 'fixed', 'start': args.temp,
                                          'end': args.temp, 'history_policy': 'retain_ema'})
    validate_schedule(settings, args.temp)
    config['temperature'] = settings
    if settings['schedule'] != 'fixed' and (args.ita_type != 'sogclr' or args.learnable_temp):
        raise ValueError('Scheduled cooling currently supports fixed-global-temperature SogCLR only')
    if config['mode'] not in ('development', 'assignment'):
        raise ValueError('mode must be development or assignment')
    if args.batch_size_train < 2 or args.epochs < 1:
        raise ValueError('Training requires batch size >= 2 and epochs >= 1')
    if config['evaluation']['every_epochs'] < 1:
        raise ValueError('evaluation.every_epochs must be positive')
    if args.warmup_epochs >= args.epochs:
        raise ValueError('warmup_epochs must be smaller than epochs')
    if config['mode'] == 'assignment':
        if (args.batch_size_train != 128 or args.epochs != 30
                or any(v is not None for v in config['subset'].values())
                or args.image_encoder != 'resnet50'
                or args.text_encoder != 'distilbert-base-uncased'
                or not args.init_model or config['evaluation']['simple_prompt']):
            raise ValueError('Assignment mode requires pretrained prescribed encoders, batch 128, '
                             '30 epochs, full datasets, and original prompt ensemble')
    paths = {key: (ROOT / value).resolve() for key, value in config['data'].items()}
    for key, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f'{key}: {path}')
    annotations = {key: json.loads(paths[key].read_text())
                   for key in ('train_annotations', 'coco_annotations')}
    if config['mode'] == 'assignment' and len(annotations['train_annotations']) != 100000:
        raise ValueError('Assignment mode expects the supplied 100,000 training pairs')
    seed = data_selection_seed(config)
    ti = select_indices(len(annotations['train_annotations']), config['subset']['train'], seed)
    vi = select_indices(len(annotations['coco_annotations']), config['subset']['coco'], seed)
    if len(ti) < args.batch_size_train:
        raise ValueError('Training subset is smaller than one complete batch')
    for indices, ann_key, root_key in ((ti, 'train_annotations', 'train_images'),
                                       (vi, 'coco_annotations', 'coco_images')):
        missing = [str(paths[root_key] / annotations[ann_key][i]['image'])
                   for i in indices if not (paths[root_key] / annotations[ann_key][i]['image']).is_file()]
        if missing:
            raise FileNotFoundError(f'{len(missing)} missing images; first: {missing[0]}')
    image_data = datasets.ImageFolder(paths['imagenet_images'])
    if len(image_data.classes) != 1000:
        raise ValueError('ImageNet must contain all 1,000 class directories in standard WNID order')
    ii = imagenet_indices(image_data.samples, image_data.classes, config['subset']['imagenet'], seed)
    manifest = {
        'train_indices': ti, 'coco_indices': vi,
        'imagenet_samples': [(str(Path(image_data.samples[i][0]).relative_to(paths['imagenet_images'])),
                              image_data.samples[i][1]) for i in ii],
        'annotation_sha256': {k: hashlib.sha256(paths[k].read_bytes()).hexdigest() for k in annotations},
        'imagenet_classes': image_data.classes,
        'training_examples_per_epoch': len(ti) // args.batch_size_train * args.batch_size_train,
        'training_batches_per_epoch': len(ti) // args.batch_size_train,
        'source_counts': {**{k: len(v) for k, v in annotations.items()}, 'imagenet': len(image_data)},
    }
    protocol = {'mode': config['mode'], 'seed': config['seed'], 'subset': config['subset'],
                'manifest_sha256': digest(manifest), 'evaluation': config['evaluation'],
                'image_res': args.image_res, 'epochs': args.epochs,
                'batch_size_train': args.batch_size_train,
                'gradient_checkpointing': config['runtime']['gradient_checkpointing'],
                'cudnn_enabled': config['runtime']['cudnn_enabled'],
                'temperature_history_policy': settings['history_policy']}
    if config['runtime'].get('preserve_checkpoint_bn'):
        protocol['checkpoint_bn_single_update'] = True
    if 'eval_amp' in config['runtime']:
        protocol['evaluation_amp'] = config['runtime']['eval_amp']
    args.train_file = str(paths['train_annotations'])
    args.train_image_root = str(paths['train_images'])
    return args, paths, annotations, ti, vi, ii, manifest, protocol


def seed_worker(worker_id):
    import numpy as np
    import torch
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def execute(config, prepared, run_dir, checkpoint_dir, evaluate_checkpoint=None, resume_checkpoint=None):
    import clip
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Subset
    from dataset import create_train_dataset
    from dataset.caption_dataset import re_eval_dataset
    from models.model_clip import CLIP
    from optim import create_optimizer
    from scheduler import create_scheduler
    from transformers import AutoTokenizer

    args, paths, annotations, ti, vi, ii, manifest, protocol = prepared
    seed = config['seed']
    torch.set_num_threads(config['runtime']['cpu_threads'])
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = config['runtime']['cudnn_enabled']
    torch.backends.cudnn.deterministic = config['runtime']['deterministic']
    if config['runtime']['deterministic']:
        torch.use_deterministic_algorithms(True, warn_only=True)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; run from a GPU-enabled WSL terminal')
    print('GPU:', torch.cuda.get_device_name(0), flush=True)
    environment = {'torch': torch.__version__, 'cuda_runtime': torch.version.cuda,
                   'cudnn_version': torch.backends.cudnn.version(),
                   'cudnn_enabled': torch.backends.cudnn.enabled,
                   'gpu': torch.cuda.get_device_name(0),
                   'gpu_memory_mb': torch.cuda.get_device_properties(0).total_memory / 2**20,
                   'cpu_threads': torch.get_num_threads()}
    (run_dir / 'environment.json').write_text(json.dumps(environment, indent=2))
    torch.cuda.reset_peak_memory_stats()
    workers = config['runtime']['num_workers']
    loader_opts = dict(num_workers=workers, pin_memory=True, worker_init_fn=seed_worker)
    if workers:
        loader_opts['prefetch_factor'] = 2
    train_data = Subset(create_train_dataset('re', args), ti)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_data, batch_size=args.batch_size_train, shuffle=True,
                              drop_last=True, generator=generator, **loader_opts)
    # Build retrieval mappings AFTER subset selection to preserve caption/image indices.
    subset_ann = run_dir / 'coco_subset.json'
    subset_ann.write_text(json.dumps([annotations['coco_annotations'][i] for i in vi]))
    from torchvision import transforms
    from PIL import Image
    val_transform = transforms.Compose([
        transforms.Resize((args.image_res, args.image_res), interpolation=Image.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ])
    coco_data = re_eval_dataset(str(subset_ann), val_transform, str(paths['coco_images']))
    coco_loader = DataLoader(coco_data, batch_size=args.batch_size_test, **loader_opts)
    imagenet_loader = clip.create_zeroshot_dataloader('imagenet', str(paths['imagenet_images']),
                                                    args.image_res, args.batch_size_test, workers)
    imagenet_loader = DataLoader(Subset(imagenet_loader.dataset, ii),
                                 batch_size=args.batch_size_test, **loader_opts)
    imagenet_loader.num_samples = len(ii)
    print(f'Data: train={len(ti)}, COCO={len(vi)} images/{len(coco_data.text)} captions, '
          f'ImageNet={len(ii)}; {len(train_loader)} training batches/epoch', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.text_encoder)
    model = CLIP(image_encoder=args.image_encoder, text_encoder=args.text_encoder,
                 embed_dim=args.embed_dim, init_model=args.init_model, world_size=1,
                 ita_type=args.ita_type, bsz=args.batch_size_train, distributed=False,
                 sogclr_gamma=args.sogclr_gamma, temp=args.temp, tau_init=args.tau_init,
                 rho_I=args.rho_I, rho_T=args.rho_T, eta_init=args.eta_init, beta_u=args.beta_u,
                 learnable_temp=args.learnable_temp, personalized_tau=args.personalized_tau,
                 use_temp_net=args.isogclr_temp_net, alpha=args.alpha,
                 vicreg_sim_coeff=args.vicreg_sim_coeff, vicreg_std_coeff=args.vicreg_std_coeff).cuda()
    if config['runtime']['gradient_checkpointing']:
        model.visual_encoder.set_grad_checkpointing(True)
        model.text_encoder.gradient_checkpointing_enable()
        if config['runtime'].get('preserve_checkpoint_bn'):
            from checkpoint_bn import preserve_checkpoint_batchnorm
            preserve_checkpoint_batchnorm(model.visual_encoder)
    args.output_dir = str(run_dir)
    # Callback is deliberately omitted from saved argument dictionaries.
    saved_args = vars(args).copy()
    (run_dir / 'args.json').write_text(json.dumps(saved_args, indent=2))
    start = time.monotonic()

    def validate(epoch):
        print(f'Validation at epoch {epoch}', flush=True)
        with torch.cuda.amp.autocast(enabled=config['runtime'].get('eval_amp', args.use_amp)):
            scores = clip.evaluation(model, coco_loader, tokenizer, 'cuda', args)
            retrieval = clip.itm_eval(*scores, coco_data.txt2img, coco_data.img2txt)
            classification = clip.zeroshot_transfer(model, imagenet_loader, 'imagenet', tokenizer,
                                                  'cuda', config['evaluation']['simple_prompt'])
        result = {'epoch': epoch,
                  'image_to_text_r1': retrieval['txt_r1'],
                  'text_to_image_r1': retrieval['img_r1'],
                  'imagenet_top1': classification['zeroshot_top1'],
                  'retrieval_mean_r1': (retrieval['txt_r1'] + retrieval['img_r1']) / 2,
                  'retrieval_details': retrieval, 'classification_details': classification,
                  'elapsed_seconds': time.monotonic() - start}
        result['assignment_score'] = (result['image_to_text_r1'] + result['text_to_image_r1']
                                      + result['imagenet_top1']) / 3
        append_json(run_dir / 'validation.jsonl', result)
        print(json.dumps(result), flush=True)
        from plot_results import plot
        plot([run_dir], run_dir / 'plots')
        return result

    if evaluate_checkpoint:
        obj = torch.load(evaluate_checkpoint, map_location='cpu')
        model.load_state_dict(obj['model'], strict=True)
        validate(obj.get('epoch', 0))
        return
    optimizer = create_optimizer(args, model)
    scheduler, _ = create_scheduler(args, optimizer)
    scaler = torch.cuda.amp.GradScaler(enabled=args.use_amp) if args.use_amp else None
    if config['evaluation']['before_training'] and not resume_checkpoint:
        validate(0)
    best_score = float('-inf')
    first_epoch, pending_validation = 0, False
    resumable = config['checkpoint'].get('resumable', False)
    if resumable and args.ita_type != 'sogclr':
        raise ValueError('Full training-state checkpointing currently supports SogCLR only')
    if resume_checkpoint:
        from training_state import restore
        state = torch.load(resume_checkpoint, map_location='cpu')
        if state['config'] != config or state['protocol_sha256'] != digest(protocol):
            raise ValueError('Resume checkpoint configuration or data protocol differs')
        restore(state, model, optimizer, scheduler, scaler, generator)
        first_epoch, pending_validation = state['epoch'], state['pending_validation']
        best_score = state['best_score']
        start -= state['elapsed_seconds']
        for name, offset in state['log_offsets'].items():
            path = run_dir / name
            if path.exists():
                with path.open('r+b') as stream:
                    stream.truncate(offset)
        print(f'Resuming at epoch {first_epoch + 1}, validation pending={pending_validation}', flush=True)
        del state

    def save_resume(epoch, pending):
        if not resumable:
            return
        from training_state import atomic_save, capture
        offsets = {name: (run_dir / name).stat().st_size if (run_dir / name).exists() else 0
                   for name in ('steps.jsonl', 'epochs.jsonl', 'validation.jsonl')}
        state = capture(model, optimizer, scheduler, scaler, generator, config, digest(protocol),
                        epoch, pending, best_score, time.monotonic() - start, offsets)
        atomic_save(state, checkpoint_dir / 'resume_last.pth')
    from temperature import temperature_at_step
    from learning_rate import cosine_lr
    initial_group_lrs = [group['lr'] for group in optimizer.param_groups]

    def batch_start_callback(epoch, batch, batches):
        if config.get('learning_rate'):
            value = cosine_lr(args.lr, config['learning_rate']['end'],
                              epoch * batches + batch, args.epochs * batches)
            for group, initial_lr in zip(optimizer.param_groups, initial_group_lrs):
                group['lr'] = value * initial_lr / args.lr
        value = temperature_at_step(config['temperature'], epoch * batches + batch, args.epochs * batches)
        # This is the actual estimator temperature; tau_init is an iSogCLR setting.
        model.temp = value
        model.criterion.temperature = value

    if args.ita_type == 'sogclr' or config.get('learning_rate'):
        args.batch_start_callback = batch_start_callback

    def step_callback(epoch, batch, batches, loss, lr, amp_scale, optimizer_step_skipped):
        torch.cuda.synchronize()
        row = {'epoch': epoch + 1, 'batch': batch + 1,
               'step': epoch * batches + batch + 1,
               'epoch_fraction': epoch + (batch + 1) / batches,
               'loss': loss, 'lr': lr, 'elapsed_seconds': time.monotonic() - start,
               'peak_gpu_memory_mb': torch.cuda.max_memory_allocated() / 2**20,
               'amp_scale': amp_scale, 'optimizer_step_skipped': optimizer_step_skipped,
               'temperature': float(model.criterion.temperature) if args.ita_type == 'sogclr' else None}
        if getattr(optimizer, 'adaptive_learning_rate', False):
            row.update(hypergradient=None if optimizer_step_skipped else optimizer.last_hypergradient,
                       hyper_lr_clamped=None if optimizer_step_skipped else optimizer.last_lr_clamped,
                       optimizer_successful_steps=optimizer.successful_steps)
        append_json(run_dir / 'steps.jsonl', row)
        print(f"Step {row['step']}: loss={loss:.6f}, lr={lr:.6g}, temperature={row['temperature']}, "
              f"peak GPU={row['peak_gpu_memory_mb']:.0f} MB", flush=True)

    args.step_callback = step_callback
    for epoch in range(first_epoch, args.epochs):
        if not pending_validation:
            epoch_start = time.monotonic()
            stats = clip.train(model, train_loader, optimizer, tokenizer, epoch, args.epochs,
                               args.warmup_epochs, 'cuda', scheduler, scaler, args)
            row = {'epoch': epoch + 1, **stats, 'epoch_seconds': time.monotonic() - epoch_start,
                   'elapsed_seconds': time.monotonic() - start,
                   'peak_gpu_memory_mb': torch.cuda.max_memory_allocated() / 2**20}
            append_json(run_dir / 'epochs.jsonl', row)
            save_resume(epoch, True)
        pending_validation = False
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        result = None
        if (epoch + 1) % config['evaluation']['every_epochs'] == 0 or epoch + 1 == args.epochs:
            result = validate(epoch + 1)
        # Keep model-only snapshots loadable by the original evaluation script.
        obj = {'model': model.state_dict(), 'epoch': epoch + 1, 'config': config,
               'run_id': run_dir.name, 'validation': result}
        target = checkpoint_dir / 'last.pth'
        temp = checkpoint_dir / 'pending.pth'
        torch.save(obj, temp)
        temp.replace(target)
        if config['checkpoint']['keep_every_epoch']:
            import shutil
            shutil.copyfile(target, checkpoint_dir / f'epoch_{epoch+1:03d}.pth')
        if result and result['assignment_score'] > best_score:
            import shutil
            best_score = result['assignment_score']
            shutil.copyfile(target, checkpoint_dir / 'best.pth')
        if scheduler:
            scheduler.step(epoch + args.warmup_epochs + 1)
        save_resume(epoch + 1, False)
        from plot_results import plot
        plot([run_dir], run_dir / 'plots')
    print(f'Finished. Best validation score: {best_score:.4f}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--set', action='append', default=[], metavar='KEY=VALUE')
    parser.add_argument('--dry-run', action='store_true', help='Validate config/data without loading models')
    parser.add_argument('--evaluate', type=Path, metavar='CHECKPOINT', help='Evaluate a trusted local checkpoint')
    parser.add_argument('--resume', type=Path, metavar='RUN_DIRECTORY', help='Resume an existing run from its latest full-state epoch boundary')
    cli = parser.parse_args()
    os.chdir(ROOT)
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    config = load_config(cli.config)
    for expression in cli.set:
        override(config, expression)
    if not isinstance(config['name'], str) or not config['name'].replace('_', '').replace('-', '').isalnum():
        raise ValueError('name must use letters, digits, underscores, or hyphens')
    prepared = prepare(config)
    if cli.dry_run:
        print(yaml.safe_dump(config, sort_keys=False))
        print('Data check passed:', {k: len(prepared[i]) for k, i in [('train', 3), ('coco', 4), ('imagenet', 5)]})
        print('Batches per epoch:', prepared[6]['training_batches_per_epoch'])
        print('Protocol:', digest(prepared[7]))
        return
    if cli.evaluate and not cli.evaluate.resolve().is_file():
        raise FileNotFoundError(cli.evaluate)
    if cli.resume:
        if cli.evaluate:
            parser.error('--resume and --evaluate are mutually exclusive')
        from result_paths import resolve_result
        run_dir = resolve_result(cli.resume)
        metadata = json.loads((run_dir / 'metadata.json').read_text())
        if metadata.get('status') == 'running' and Path(f'/proc/{metadata.get("pid", -1)}').exists():
            raise RuntimeError('Run appears to be active; refusing concurrent resume')
        checkpoint_dir = Path(metadata['checkpoint_dir'])
        resume_checkpoint = checkpoint_dir / 'resume_last.pth'
        if not resume_checkpoint.exists():
            raise FileNotFoundError('No full training checkpoint; model-only checkpoints cannot resume training')
        if yaml.safe_load((run_dir / 'config.yaml').read_text()) != config:
            raise ValueError('Resume config differs from the recorded run')
        with zipfile.ZipFile(run_dir / 'source.zip') as archive:
            sources = list((ROOT / 'bimodal_exps').rglob('*.py'))
            sources += [ROOT / 'scripts' / name for name in (
                'experiment.py', 'training_state.py', 'checkpoint_bn.py', 'temperature.py', 'learning_rate.py')]
            for source in sources:
                if archive.read(str(source.relative_to(ROOT))) != source.read_bytes():
                    raise ValueError(f'Resume training source changed: {source}')
        packages = {f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions()}
        if packages != set((run_dir / 'packages.txt').read_text().splitlines()):
            raise ValueError('Resume packages differ')
        metadata.setdefault('resumptions', []).append(datetime.now(timezone.utc).isoformat())
        metadata['status'] = 'running'
        metadata['pid'] = os.getpid()
        metadata.pop('error', None)
        metadata.pop('finished_utc', None)
        run_recorded(config, prepared, run_dir, checkpoint_dir, metadata, resume_checkpoint=resume_checkpoint)
        return
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%SZ}_{config['name']}_{uuid.uuid4().hex[:6]}"
    run_dir, checkpoint_dir = ROOT / 'results' / run_id, ROOT / 'checkpoints' / run_id
    run_dir.mkdir(parents=True)
    checkpoint_dir.mkdir(parents=True)
    (run_dir / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    (run_dir / 'data_manifest.json').write_text(json.dumps(prepared[6], indent=2))
    (run_dir / 'source.patch').write_text(git('diff', 'HEAD', '--', 'bimodal_exps', 'scripts', 'configs', 'requirements-experiments.txt', '.gitignore'))
    with zipfile.ZipFile(run_dir / 'source.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for folder in ('bimodal_exps', 'scripts', 'configs'):
            for path in (ROOT / folder).rglob('*'):
                if path.is_file() and '__pycache__' not in path.parts:
                    archive.write(path, path.relative_to(ROOT))
    packages = sorted(f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions())
    (run_dir / 'packages.txt').write_text('\n'.join(packages) + '\n')
    metadata = {'run_id': run_id, 'started_utc': now.isoformat(), 'status': 'running', 'pid': os.getpid(),
                'git_commit': git('rev-parse', 'HEAD'), 'git_status': git('status', '--porcelain'),
                'python': sys.version, 'executable': sys.executable,
                'checkpoint_dir': str(checkpoint_dir), 'protocol': prepared[7],
                'protocol_sha256': digest(prepared[7]),
                'operation': 'evaluation' if cli.evaluate else 'training',
                'evaluated_checkpoint': str(cli.evaluate.resolve()) if cli.evaluate else None}
    metadata_path = run_dir / 'metadata.json'
    metadata_path.write_text(json.dumps(metadata, indent=2))
    print('Run:', run_dir, flush=True)
    run_recorded(config, prepared, run_dir, checkpoint_dir, metadata,
                 evaluate_checkpoint=cli.evaluate.resolve() if cli.evaluate else None)


def run_recorded(config, prepared, run_dir, checkpoint_dir, metadata, evaluate_checkpoint=None, resume_checkpoint=None):
    metadata_path = run_dir / 'metadata.json'
    metadata_path.write_text(json.dumps(metadata, indent=2))
    stdout, stderr = sys.stdout, sys.stderr
    started = time.monotonic()
    with (run_dir / 'console.log').open('a' if resume_checkpoint else 'w', buffering=1) as log:
        sys.stdout, sys.stderr = Tee(stdout, log), Tee(stderr, log)
        try:
            execute(config, prepared, run_dir, checkpoint_dir, evaluate_checkpoint, resume_checkpoint)
            metadata['status'] = 'completed'
        except BaseException as error:
            metadata['status'] = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
            metadata['error'] = str(error)
            traceback.print_exc()
            raise
        finally:
            metadata['elapsed_seconds'] = time.monotonic() - started
            metadata['finished_utc'] = datetime.now(timezone.utc).isoformat()
            metadata_path.write_text(json.dumps(metadata, indent=2))
            sys.stdout, sys.stderr = stdout, stderr
            from plot_results import plot
            plot([run_dir], run_dir / 'plots')


if __name__ == '__main__':
    main()
