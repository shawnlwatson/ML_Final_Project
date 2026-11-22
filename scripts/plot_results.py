#!/usr/bin/env python3
"""Plot saved runs without loading models or rerunning training."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import yaml
from result_paths import resolve_result

ROOT = Path(__file__).resolve().parents[1]


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def experiment_label(config, include_seed=False):
    """Keep plot names readable while preserving full run IDs in metadata."""
    settings = config.get('temperature', {})
    start = settings.get('start', config.get('training', {}).get('temp'))
    end = settings.get('end', start)
    schedule = settings.get('schedule', 'fixed')
    if isinstance(start, (int, float)) and isinstance(end, (int, float)):
        label = f'{schedule}_{start:g}_{end:g}' if schedule != 'fixed' else f'fixed_{start:g}'
        loss = config.get('training', {}).get('ita_type', 'sogclr')
        label = label if loss == 'sogclr' else f'{loss}_{label}'
        optimizer = config.get('training', {}).get('opt', 'adamw').lower()
        if optimizer != 'adamw':
            label = f'{optimizer}_{label}'
        if optimizer in ('sgd', 'nesterov', 'momentum') and 'lr' in config.get('training', {}):
            settings = config['training']
            label += f' (lr={settings["lr"]:g}, m={settings.get("momentum", 0.9):g})'
        if optimizer == 'hyper_sgd':
            settings = config['training']
            label += f' (lr0={settings["lr"]:g}, beta={settings.get("hypergrad_lr", 1e-6):g}, m={settings.get("momentum", 0.9):g})'
        if config.get('learning_rate'):
            label += f' LR cosine → {config["learning_rate"]["end"]:g}'
    else:
        label = config['name']
    return f'{label} (seed {config["seed"]})' if include_seed else label


def plot(run_dirs, output, compare_seeds=False, notice=None):
    runs = []
    for folder in run_dirs:
        folder = resolve_result(folder)
        metadata = json.loads((folder / 'metadata.json').read_text())
        config = yaml.safe_load((folder / 'config.yaml').read_text())
        runs.append((folder, metadata, config, read_rows(folder / 'steps.jsonl'),
                     read_rows(folder / 'validation.jsonl')))
    if compare_seeds:
        protocols = [{k: v for k, v in r[1]['protocol'].items() if k != 'seed'} for r in runs]
        if len({json.dumps(p, sort_keys=True) for p in protocols}) != 1:
            raise ValueError('Seed comparisons require the same data, evaluation protocol, and budget')
        manifests = [json.loads((r[0] / 'data_manifest.json').read_text()) for r in runs]
        if len({json.dumps(m, sort_keys=True) for m in manifests}) != 1:
            raise ValueError('Seed comparisons require identical selected examples')
    elif len({r[1]['protocol_sha256'] for r in runs}) > 1:
        raise ValueError('Runs have different data/evaluation protocols or training budgets; plot separately')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    mode = runs[0][2]['mode']
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    if notice:
        fig.suptitle(notice, color='darkred', fontsize=12)
    summary = []
    for folder, metadata, config, steps, vals in runs:
        label = experiment_label(config, compare_seeds)
        skipped = sum(bool(s.get('optimizer_step_skipped')) for s in steps)
        plot_label = f'{label} [{skipped} AMP skip]' if skipped else label
        if steps:
            axes[0, 0].plot([s['step'] for s in steps], [s['loss'] for s in steps], marker='.', label=plot_label)
            axes[0, 1].plot([s['step'] for s in steps], [s['lr'] for s in steps], marker='.', label=plot_label)
        for ax, key in ((axes[0, 2], 'image_to_text_r1'), (axes[1, 0], 'text_to_image_r1'),
                        (axes[1, 1], 'imagenet_top1'), (axes[1, 2], 'assignment_score')):
            if vals:
                ax.plot([v['epoch'] for v in vals], [v[key] for v in vals], marker='o', label=plot_label)
        best = max(vals, key=lambda v: v['assignment_score']) if vals else {}
        status = 'completed_with_warnings' if metadata['status'] == 'completed' and skipped else metadata['status']
        summary.append({'run_id': folder.name, 'experiment': label, 'mode': mode, 'status': status,
                        'training_seed': config.get('seed'),
                        'data_seed': config.get('data_seed', config.get('seed')),
                        'loss': config['training']['ita_type'], 'optimizer': config['training']['opt'],
                        'initial_learning_rate': config['training'].get('lr'),
                        'momentum': config['training'].get('momentum') if config['training']['opt'].lower() in ('sgd', 'nesterov', 'momentum', 'hyper_sgd') else None,
                        'lr_schedule': config.get('learning_rate', {}).get('schedule', config['training'].get('sched')),
                        'hypergrad_lr': config['training'].get('hypergrad_lr'),
                        'hyper_lr_clamped_batches': sum(s.get('hyper_lr_clamped') is True for s in steps),
                        'temperature_schedule': config.get('temperature', {}).get('schedule', 'fixed'),
                        'training_steps': len(steps), 'successful_optimizer_updates': len(steps) - skipped,
                        'best_epoch': best.get('epoch'),
                        **{k: best.get(k) for k in ('image_to_text_r1', 'text_to_image_r1', 'imagenet_top1', 'assignment_score')},
                        'last_loss': steps[-1]['loss'] if steps else None,
                        'start_temperature': config.get('temperature', {}).get('start'),
                        'end_temperature': config.get('temperature', {}).get('end'),
                        'final_epoch': vals[-1]['epoch'] if vals else None,
                        'final_assignment_score': vals[-1]['assignment_score'] if vals else None,
                        **{'final_' + key: vals[-1].get(key) if vals else None
                           for key in ('image_to_text_r1', 'text_to_image_r1', 'imagenet_top1')},
                        'skipped_optimizer_updates': skipped,
                        'zero_loss_batches': sum(s['loss'] == 0.0 for s in steps),
                        'peak_gpu_memory_mb': max((s['peak_gpu_memory_mb'] for s in steps), default=None)})
    titles = ['Training loss (compare only within the same loss)', 'Learning rate',
              'Image → text Recall@1 (%)', 'Text → image Recall@1 (%)',
              'ImageNet zero-shot top-1 (%)', 'Mean of the three required metrics (%)']
    for index, (ax, title) in enumerate(zip(axes.flat, titles)):
        ax.set_title(title)
        ax.set_xlabel('Training batch' if index < 2 else 'Completed training epochs (0 = initialization)')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if index >= 2:
            ax.set_ylim(bottom=0)
        if index == 1:
            ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
        ax.grid(alpha=0.2)
        if ax.lines:
            ax.legend(fontsize=7)
        else:
            ax.text(0.5, 0.5, 'No measurements yet', ha='center', transform=ax.transAxes)
    subtitle = 'DEVELOPMENT SUBSETS · not a full assignment result' if mode == 'development' else 'Full assignment protocol'
    fig.suptitle(f'CLIP training experiments — {subtitle}', fontsize=14)
    fig.savefig(output / 'overview.png', dpi=160)
    fig.savefig(output / 'overview.svg')
    plt.close(fig)
    with (output / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    if notice:
        fig.suptitle(notice, color='darkred', fontsize=10)
    for folder, metadata, config, steps, vals in runs:
        points = [s for s in steps if s.get('temperature') is not None]
        if points:
            ax.plot([s['step'] for s in points], [s['temperature'] for s in points],
                    label=experiment_label(config, compare_seeds), linewidth=2)
    ax.set(xlabel='Training batch', ylabel='Temperature', title=f'Global temperature — {mode} runs')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.2)
    if ax.lines:
        ax.legend(fontsize=8)
    fig.savefig(output / 'temperature.png', dpi=160)
    fig.savefig(output / 'temperature.svg')
    plt.close(fig)
    return output / 'overview.png'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'results' / 'comparison')
    parser.add_argument('--compare-seeds', action='store_true', help='Allow different training seeds on identical selected data')
    parser.add_argument('--notice', help='Visible qualification printed on both figures')
    args = parser.parse_args()
    print(plot(args.runs, args.output, compare_seeds=args.compare_seeds, notice=args.notice))
