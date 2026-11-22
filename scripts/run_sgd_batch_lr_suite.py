#!/usr/bin/env python3
"""Run two batch cosine LR trials and plot with a measured historical control."""
import copy
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import zipfile

from experiment import ROOT, load_config, prepare, digest
from plot_results import plot
from run_cooling_suite import summarize_updates

REFERENCE = ROOT / 'results/archive/runs/20261120T173852Z_sgd_fixed_0p01_constant_lr_0p01_2e400b_1efe18'
CONFIGS = ['sgd_batch_cosine_lr_0p003_400.yaml', 'sgd_batch_cosine_lr_0p01_400.yaml']


def main():
    reference_config = load_config(REFERENCE / 'config.yaml')
    reference_metadata = json.loads((REFERENCE / 'metadata.json').read_text())
    if reference_metadata['status'] != 'completed':
        raise ValueError('Historical fixed-LR control must be completed')
    reference_manifest = json.loads((REFERENCE / 'data_manifest.json').read_text())
    for name in CONFIGS:
        config = load_config(ROOT / 'configs' / name)
        prepared = prepare(config)
        if digest(prepared[7]) != reference_metadata['protocol_sha256'] or digest(prepared[6]) != digest(reference_manifest):
            raise ValueError('Historical control protocol or selected data differ')
        left, right = copy.deepcopy(config), copy.deepcopy(reference_config)
        for obj in (left, right):
            obj.pop('name')
            obj.pop('learning_rate', None)
            obj['training'].pop('lr')
        if left != right:
            raise ValueError('Historical control settings differ beyond LR treatment')
    with zipfile.ZipFile(REFERENCE / 'source.zip') as archive:
        for path in (ROOT / 'bimodal_exps').rglob('*.py'):
            if archive.read(str(path.relative_to(ROOT))) != path.read_bytes():
                raise ValueError(f'Historical control model/training source differs: {path}')
    packages = {f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions()}
    if packages != set((REFERENCE / 'packages.txt').read_text().splitlines()):
        raise ValueError('Historical control packages differ')
    del prepared
    before = set((ROOT / 'results').glob('sgd_batch_lr_400_*'))
    subprocess.run([sys.executable, '-u', str(ROOT / 'scripts/run_cooling_suite.py'),
                    '--name', 'sgd_batch_lr_400', '--vary-learning-rate', '--configs', *CONFIGS],
                   cwd=ROOT, check=True)
    created = set((ROOT / 'results').glob('sgd_batch_lr_400_*')) - before
    if len(created) != 1:
        raise RuntimeError('Cannot uniquely identify the completed suite')
    suite = created.pop()
    state = json.loads((suite / 'suite.json').read_text())
    runs = [Path(row['run_dir']) for row in state['runs']] + [REFERENCE]
    for run in runs:
        manifest = json.loads((run / 'data_manifest.json').read_text())
        if manifest != reference_manifest:
            raise ValueError('Completed comparison data differ')
        rows = [json.loads(line) for line in (run / 'steps.jsonl').read_text().splitlines()]
        summarize_updates(rows, 800)
    output = plot(runs, suite / 'comparison_with_fixed',
                  notice='Fixed LR 0.01 is a completed historical control; cosine LR updates every batch')
    state['fixed_control_run'] = str(REFERENCE)
    state['fixed_comparison_plot'] = str(output)
    state['historical_control_note'] = (
        'Matched config except LR, data manifests, protocol, packages, and bimodal source verified. '
        'Runner changed to add optional batch LR callback; historical fixed run used the prior runner.')
    (suite / 'suite.json').write_text(json.dumps(state, indent=2))
    print('Comparison with fixed LR:', output, flush=True)


if __name__ == '__main__':
    main()
