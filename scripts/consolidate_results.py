#!/usr/bin/env python3
"""Archive raw experiments without deletion and rebuild four report comparisons."""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import yaml

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
ARCHIVE = RESULTS / 'archive'


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def classify(config, metadata):
    training = config['training']
    if metadata.get('status') != 'completed':
        return 'discarded', 'Execution failure; not evidence of trained performance'
    if config['subset']['train'] != 51200 or training['epochs'] != 2:
        return 'discarded', 'Archived screening/setup run; different budget, not selected for report comparison'
    if training['opt'] == 'adamw':
        if config['temperature']['end'] == .0005:
            return 'discarded', 'Extreme temperature floor underperformed the fixed-temperature control'
        return 'promising', 'Temperature candidate, matched control, or seed replication'
    if training['opt'] == 'hyper_sgd':
        return 'discarded', 'Hypergradient configuration performed near chance'
    if training['lr'] == .03:
        return 'discarded', 'Constant LR 0.03 performed near chance'
    if training['lr'] == .003:
        return 'discarded', 'Batch cosine LR starting at 0.003 underperformed 0.01'
    return 'promising', 'Retained SGD candidate or matched fixed-temperature control'


def describe(config):
    t = config['training']
    temp = config.get('temperature', {})
    start = temp.get('start', t.get('temp'))
    end = temp.get('end', start)
    ts = temp.get('schedule', 'fixed')
    temperature = f'T fixed {start:g}' if ts == 'fixed' else f'T {ts} {start:g} → {end:g}'
    if t['opt'] == 'hyper_sgd':
        lr = f'LR adaptive {t["lr"]:g} (β={t["hypergrad_lr"]:g})'
    elif config.get('learning_rate'):
        lr = f'LR batch cosine {t["lr"]:g} → {config["learning_rate"]["end"]:g}'
    elif t.get('sched') == 'cosine':
        lr = f'LR epoch cosine {t["lr"]:g}'
    else:
        lr = f'LR fixed {t["lr"]:g}'
    return temperature + ' | ' + lr


def write_csv(path, records):
    if records:
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


def overview(records, output, title):
    groups = {}
    for record in records:
        # Failed and setup runs remain in the table, never presented as trained scores.
        if record['status'] != 'completed' or record['final_score'] is None or record['train_pairs'] < 2560:
            continue
        key = record['comparison_group']
        groups.setdefault(key, []).append(record)
    ordered_groups = sorted(groups.items())
    fig, axes = plt.subplots(max(1, len(groups)), 1,
                             figsize=(14, max(4, sum(max(2.8, len(g) * .65 + 1.2) for g in groups.values()))),
                             gridspec_kw={'height_ratios': [max(2, len(members)) for _, members in ordered_groups] or [1]},
                             squeeze=False, constrained_layout=True)
    for ax, (group, members) in zip(axes.flat, ordered_groups):
        positions = list(range(len(members)))
        ax.barh([x - .18 for x in positions], [r['final_score'] for r in members], height=.34, label='Final epoch')
        ax.barh([x + .18 for x in positions], [r['best_score'] for r in members], height=.34, label='Best trained epoch', alpha=.65)
        ax.set_yticks(positions, [r['label'] for r in members], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(group.split('; protocol')[0], fontsize=10)
        ax.set_xlabel('Mean retrieval/zero-shot score (%)')
        ax.grid(axis='x', alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle(title + '\nPanels have separate training budgets, validation protocols, and seeds; do not rank across panels.', fontsize=11)
    fig.savefig(output / 'overview.png', dpi=160)
    fig.savefig(output / 'overview.svg')
    plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)
    ARCHIVE.mkdir(exist_ok=True)
    existing = [p for p in RESULTS.iterdir() if p.is_dir() and p.name not in ('archive', 'adamw', 'sgd')]
    move_plan = []
    for path in existing:
        kind = 'runs' if (path / 'config.yaml').exists() else ('launches' if path.name == 'launches' else 'suites_and_diagnostics')
        target = ARCHIVE / kind / path.name if kind != 'launches' else ARCHIVE / 'launches'
        if target.exists():
            raise FileExistsError(target)
        # A completed suite may contain failed runs; a running job must not be moved.
        metadata = path / ('metadata.json' if kind == 'runs' else 'suite.json')
        if metadata.exists() and json.loads(metadata.read_text()).get('status') == 'running':
            raise RuntimeError(f'Running or stale-running experiment requires inspection: {path}')
        move_plan.append((path, target))
    # Hash original files before relocation to verify that no evidence changed.
    hashes = {}
    for source, target in move_plan:
        for file in source.rglob('*'):
            if file.is_file():
                hashes[str((target / file.relative_to(source)).relative_to(RESULTS))] = hashlib.sha256(file.read_bytes()).hexdigest()
    for source, target in move_plan:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(target))
    for relative, expected in hashes.items():
        if hashlib.sha256((RESULTS / relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'Archive integrity mismatch: {relative}')
    all_records = []
    for run in sorted((ARCHIVE / 'runs').iterdir()):
        config = yaml.safe_load((run / 'config.yaml').read_text())
        metadata = json.loads((run / 'metadata.json').read_text())
        bucket, reason = classify(config, metadata)
        optimizer = 'adamw' if config['training']['opt'] == 'adamw' else 'sgd'
        measurements = [r for r in rows(run / 'validation.jsonl') if r['epoch'] > 0]
        complete = metadata.get('status') == 'completed'
        final = measurements[-1] if complete and measurements else {}
        best = max(measurements, key=lambda r: r['assignment_score']) if complete and measurements else {}
        steps = rows(run / 'steps.jsonl')
        train_pairs = config['subset']['train']
        batches = train_pairs // config['training']['batch_size_train']
        seed = config['seed']
        protocol = metadata.get('protocol', {})
        subset = config['subset']
        group = (f'{config["training"]["epochs"]} epochs × {batches} batches × {config["training"]["batch_size_train"]}; '
                 f'COCO {subset["coco"]}, ImageNet {subset["imagenet"]}; seed {seed}; '
                 f'protocol {metadata.get("protocol_sha256", "unknown")[:6]}')
        record = dict(optimizer=optimizer, category=bucket, label=describe(config),
                      reason=reason, status=metadata.get('status'), seed=seed,
                      train_pairs=train_pairs, epochs=config['training']['epochs'],
                      batches_per_epoch=batches, attempted_batches=len(steps),
                      amp_skips=sum(bool(r.get('optimizer_step_skipped')) for r in steps),
                      final_epoch=final.get('epoch'), final_score=final.get('assignment_score'),
                      final_image_to_text_r1=final.get('image_to_text_r1'),
                      final_text_to_image_r1=final.get('text_to_image_r1'),
                      final_imagenet_top1=final.get('imagenet_top1'),
                      best_epoch=best.get('epoch'), best_score=best.get('assignment_score'),
                      comparison_group=group, run_id=run.name,
                      raw_run=str(run.relative_to(RESULTS)), checkpoint=str(Path('checkpoints') / run.name))
        all_records.append(record)
    for optimizer in ('adamw', 'sgd'):
        for category in ('promising', 'discarded'):
            output = RESULTS / optimizer / category
            output.mkdir(parents=True, exist_ok=True)
            selected = [r for r in all_records if r['optimizer'] == optimizer and r['category'] == category]
            compact_keys = ('label', 'seed', 'train_pairs', 'epochs', 'batches_per_epoch',
                            'status', 'final_score', 'best_score', 'best_epoch',
                            'final_image_to_text_r1', 'final_text_to_image_r1',
                            'final_imagenet_top1', 'amp_skips', 'reason', 'raw_run')
            write_csv(output / 'summary.csv', [{key: r[key] for key in compact_keys} for r in selected])
            (output / 'summary.json').write_text(json.dumps(selected, indent=2))
            overview(selected, output, f'{optimizer.upper()} — {category}' + (' / screening / setup' if category == 'discarded' else ' candidates and controls'))
            lines = [f'# {optimizer.upper()}: {category}', '', '[Comparison chart](overview.png) · [All metrics](summary.csv)', '',
                     'Final score is measured after training; best score uses trained epochs only. Failed runs have no trained score.',
                     'Compare only within matching budget/protocol/seed panels. Screening results are historical evidence, not equivalent full-budget failures.', '',
                     '| Experiment | Seed | Budget | Final score | Best score | Decision |',
                     '|---|---:|---|---:|---:|---|']
            for r in selected:
                fmt = lambda value: '—' if value is None else f'{value:.3f}'
                label = r['label'].replace('|', '·')
                lines.append(f'| [{label}](../../{r["raw_run"]}) | {r["seed"]} | {r["epochs"]} × {r["batches_per_epoch"]} | {fmt(r["final_score"])} | {fmt(r["best_score"])} | {r["reason"]} |')
            (output / 'README.md').write_text('\n'.join(lines) + '\n')
            report = ROOT / 'reports' / optimizer / category
            report.mkdir(parents=True, exist_ok=True)
            for name in ('overview.png', 'overview.svg', 'summary.csv', 'summary.json'):
                shutil.copyfile(output / name, report / name)
            (report / 'README.md').write_text((output / 'README.md').read_text().replace(
                '(../../archive/', '(../../../results/archive/'))
    write_csv(RESULTS / 'inventory.csv', all_records)
    prior = ARCHIVE / 'integrity_manifest.json'
    manifest = json.loads(prior.read_text()) if prior.exists() else {'files': {}}
    manifest['files'].update(hashes)
    manifest['verified_utc'] = datetime.now(timezone.utc).isoformat()
    manifest['run_count'] = len(all_records)
    prior.write_text(json.dumps(manifest, indent=2))
    (RESULTS / 'README.md').write_text('''# Experiment results: start here

| Optimizer | Promising candidates and matched controls | Discarded trials and earlier screens |
|---|---|---|
| AdamW | [Comparison](adamw/promising/README.md) | [Comparison](adamw/discarded/README.md) |
| SGD | [Comparison](sgd/promising/README.md) | [Comparison](sgd/discarded/README.md) |

Each view contains one comparison chart, a compact table, and CSV/JSON metrics.
Use final scores for a fixed training budget and best scores for checkpoint selection; keep these separate.
Different budgets, validation pools, and seeds appear in separate panels.
“Promising” includes controls needed to interpret candidate improvements.
“Discarded” also includes setup checks and screens that were superseded, not necessarily invalid methods.

AdamW candidate: temperature cosine 0.03 → 0.005, replicated with training seed 82.
SGD candidate: temperature cosine 0.03 → 0.005 with batch cosine LR 0.01 → 0.0001.
The earlier epoch cosine SGD schedule remains a historical candidate: its final score was higher
than the latest batch cosine candidate, so the newest schedule is not the best SGD result ever.
Single-seed results do not establish statistical significance. Changing the temperature endpoints
does not isolate annealing from the effect of using a warmer temperature.

All original files are preserved byte-for-byte under [archive](archive/); weights remain in
`../checkpoints/`. [inventory.csv](inventory.csv) maps every run to its category and archived path.
Old absolute paths embedded in archived metadata/logs describe their original locations;
use the inventory to locate them now. No checkpoint, metric, log, or source snapshot was deleted.
Old suite plots are historical artifacts; the four views above are the report entry points.

Rebuild these views with `.venv/bin/python scripts/consolidate_results.py`.
''')
    print(f'Archived {len(move_plan)} folders; indexed {len(all_records)} runs; verified {len(hashes)} original files.')
    for optimizer in ('adamw', 'sgd'):
        print(optimizer, {category: sum(r['optimizer'] == optimizer and r['category'] == category for r in all_records)
                          for category in ('promising', 'discarded')})


if __name__ == '__main__':
    main()
