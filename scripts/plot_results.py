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

ROOT = Path(__file__).resolve().parents[1]


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def plot(run_dirs, output):
    runs = []
    for folder in run_dirs:
        folder = Path(folder)
        metadata = json.loads((folder / 'metadata.json').read_text())
        config = yaml.safe_load((folder / 'config.yaml').read_text())
        runs.append((folder, metadata, config, read_rows(folder / 'steps.jsonl'),
                     read_rows(folder / 'validation.jsonl')))
    if len({r[1]['protocol_sha256'] for r in runs}) > 1:
        raise ValueError('Runs have different data/evaluation protocols or training budgets; plot separately')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    mode = runs[0][2]['mode']
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    summary = []
    for folder, metadata, config, steps, vals in runs:
        label = config['name'] + ' · ' + folder.name.rsplit('_', 1)[-1]
        if steps:
            axes[0, 0].plot([s['step'] for s in steps], [s['loss'] for s in steps], marker='.', label=label)
            axes[0, 1].plot([s['step'] for s in steps], [s['lr'] for s in steps], marker='.', label=label)
        for ax, key in ((axes[0, 2], 'image_to_text_r1'), (axes[1, 0], 'text_to_image_r1'),
                        (axes[1, 1], 'imagenet_top1'), (axes[1, 2], 'assignment_score')):
            if vals:
                ax.plot([v['epoch'] for v in vals], [v[key] for v in vals], marker='o', label=label)
        best = max(vals, key=lambda v: v['assignment_score']) if vals else {}
        summary.append({'run_id': folder.name, 'mode': mode, 'status': metadata['status'],
                        'loss': config['training']['ita_type'], 'optimizer': config['training']['opt'],
                        'temperature_schedule': config.get('temperature', {}).get('schedule', 'fixed'),
                        'training_steps': len(steps), 'best_epoch': best.get('epoch'),
                        **{k: best.get(k) for k in ('image_to_text_r1', 'text_to_image_r1', 'imagenet_top1', 'assignment_score')},
                        'last_loss': steps[-1]['loss'] if steps else None,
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
    for folder, metadata, config, steps, vals in runs:
        points = [s for s in steps if s.get('temperature') is not None]
        if points:
            ax.plot([s['step'] for s in points], [s['temperature'] for s in points],
                    label=config['name'], linewidth=2)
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
    args = parser.parse_args()
    print(plot(args.runs, args.output))
