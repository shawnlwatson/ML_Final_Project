#!/usr/bin/env python3
"""Train one new seed and compare it with a completed run on identical selected data."""
import argparse
import ast
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import uuid
import zipfile

import yaml
from experiment import ROOT, load_config, prepare, digest, data_selection_seed


def comparable_settings(config):
    return {k: v for k, v in config.items() if k not in ('name', 'seed', 'data_seed')}


def execution_ast(source):
    # The only supported compatibility exception is data-selection seed plumbing.
    # Data selection itself is checked against the complete saved manifest.
    tree = ast.parse(source)
    tree.body = [node for node in tree.body if not (isinstance(node, ast.FunctionDef)
                 and node.name in ('prepare', 'data_selection_seed'))]
    return ast.dump(tree, include_attributes=False)


def verify_reference(config, prepared, reference):
    old_config = yaml.safe_load((reference / 'config.yaml').read_text())
    metadata = json.loads((reference / 'metadata.json').read_text())
    if metadata['status'] != 'completed' or metadata.get('operation') != 'training':
        raise ValueError('Reference must be a completed training run')
    if comparable_settings(config) != comparable_settings(old_config):
        raise ValueError('Replication must retain all settings except run name and training seed')
    if config['seed'] == old_config['seed']:
        raise ValueError('Replication requires a different training seed')
    if data_selection_seed(config) != data_selection_seed(old_config):
        raise ValueError('Replication must retain the original data-selection seed')
    manifest = json.loads((reference / 'data_manifest.json').read_text())
    if digest(manifest) != digest(prepared[6]):
        raise ValueError('Selected training/validation examples differ from reference')
    old_protocol = {k: v for k, v in metadata['protocol'].items() if k != 'seed'}
    new_protocol = {k: v for k, v in prepared[7].items() if k != 'seed'}
    if old_protocol != new_protocol:
        raise ValueError('Non-seed evaluation/training protocol differs')
    with zipfile.ZipFile(reference / 'source.zip') as archive:
        paths = [str(p.relative_to(ROOT)) for p in (ROOT / 'bimodal_exps').rglob('*.py')]
        paths += ['scripts/temperature.py']
        for name in paths:
            if archive.read(name) != (ROOT / name).read_bytes():
                raise ValueError(f'Training code differs: {name}')
        if execution_ast(archive.read('scripts/experiment.py')) != execution_ast((ROOT / 'scripts/experiment.py').read_bytes()):
            raise ValueError('Experiment execution code differs beyond data-seed plumbing')
    packages = {f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions()}
    if packages != set((reference / 'packages.txt').read_text().splitlines()):
        raise ValueError('Installed packages differ from reference')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/cosine_0p03_0p005_seed82.yaml')
    parser.add_argument('--reference', type=Path, default=ROOT / 'results/archive/runs/20261118T144909Z_cosine_0p03_0p005_5c467c')
    parser.add_argument('--preflight', action='store_true')
    cli = parser.parse_args()
    config = load_config(cli.config)
    prepared = prepare(config)
    reference = cli.reference.resolve()
    verify_reference(config, prepared, reference)
    print(f'Preflight passed: training seed {config["seed"]}, data seed {data_selection_seed(config)}, '
          f'{len(prepared[3])} pairs, {prepared[6]["training_batches_per_epoch"]} batches/epoch, '
          f'{config["training"]["epochs"]} epochs', flush=True)
    if cli.preflight:
        return
    del prepared
    suite = ROOT / 'results' / ('seed_replication_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
                                + '_' + uuid.uuid4().hex[:6])
    suite.mkdir(parents=True)
    state = {'status': 'running', 'reference_run': str(reference),
             'training_seed': config['seed'], 'data_seed': data_selection_seed(config),
             'started_utc': datetime.now(timezone.utc).isoformat()}

    def save():
        (suite / 'suite.json').write_text(json.dumps(state, indent=2))

    print('Suite:', suite, flush=True)
    save()
    try:
        with subprocess.Popen([sys.executable, '-u', str(ROOT / 'scripts/experiment.py'), str(cli.config.resolve())],
                              cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1) as child:
            for line in child.stdout:
                print(line, end='', flush=True)
                if line.startswith('Run: '):
                    state['run_dir'] = line.strip()[5:]
                    save()
            code = child.wait()
        if code:
            raise RuntimeError(f'Replication exited with code {code}')
        run = Path(state['run_dir'])
        old_manifest = json.loads((reference / 'data_manifest.json').read_text())
        if old_manifest != json.loads((run / 'data_manifest.json').read_text()):
            raise RuntimeError('Replication changed selected data')
        rows = [json.loads(line) for line in (run / 'steps.jsonl').read_text().splitlines()]
        expected = config['training']['epochs'] * old_manifest['training_batches_per_epoch']
        if len(rows) != expected or any(r['optimizer_step_skipped'] for r in rows):
            raise RuntimeError(f'Replication did not complete {expected} successful updates')
        old_rows = [json.loads(line) for line in (reference / 'steps.jsonl').read_text().splitlines()]
        if [r['lr'] for r in rows] != [r['lr'] for r in old_rows]:
            raise RuntimeError('Learning-rate histories differ')
        from plot_results import plot
        plot([reference, run], suite / 'comparison', compare_seeds=True)
        state.update(status='completed', comparison_plot=str(suite / 'comparison/overview.png'))
    except BaseException as error:
        state.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=str(error))
        raise
    finally:
        state['finished_utc'] = datetime.now(timezone.utc).isoformat()
        save()


if __name__ == '__main__':
    main()
