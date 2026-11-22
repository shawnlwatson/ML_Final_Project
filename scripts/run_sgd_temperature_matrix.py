#!/usr/bin/env python3
"""Two fresh SGD cooling runs, with two completed fixed-temperature controls."""
import argparse
import copy
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import uuid
import zipfile

from experiment import ROOT, digest, load_config, prepare
from plot_results import plot
from run_cooling_suite import summarize_updates

CONFIGS = [
    'sgd_fixed_lr_0p01_temp_cosine_0p03_0p005_400.yaml',
    'sgd_cosine_lr_0p01_0p0001_temp_cosine_0p03_0p005_400.yaml',
]
REFERENCES = [
    ROOT / 'results/archive/runs/20261120T173852Z_sgd_fixed_0p01_constant_lr_0p01_2e400b_1efe18',
    ROOT / 'results/archive/runs/20261121T002604Z_sgd_lr_cosine_0p01_0p0001_2e400b_045f02',
]


def matched_except_temperature(fresh, reference):
    normalized = []
    for config in (fresh, reference):
        obj = copy.deepcopy(config)
        obj.pop('name')
        obj.pop('temperature')
        obj['training'].pop('temp')
        normalized.append(obj)
    if normalized[0] != normalized[1]:
        raise ValueError('Paired configurations differ beyond temperature')


def preflight():
    packages = {f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions()}
    signatures = set()
    for name, reference in zip(CONFIGS, REFERENCES):
        config = load_config(ROOT / 'configs' / name)
        prepared = prepare(config)
        metadata = json.loads((reference / 'metadata.json').read_text())
        if metadata['status'] != 'completed' or metadata.get('operation', 'training') != 'training':
            raise ValueError('Reference must be completed training')
        matched_except_temperature(config, load_config(reference / 'config.yaml'))
        if metadata['protocol_sha256'] != digest(prepared[7]):
            raise ValueError('Reference protocol differs')
        manifest = json.loads((reference / 'data_manifest.json').read_text())
        if digest(manifest) != digest(prepared[6]):
            raise ValueError('Selected data differ')
        signatures.add(digest(manifest))
        if packages != set((reference / 'packages.txt').read_text().splitlines()):
            raise ValueError('Installed packages differ')
        with zipfile.ZipFile(reference / 'source.zip') as archive:
            paths = list((ROOT / 'bimodal_exps').rglob('*.py')) + [ROOT / 'scripts/temperature.py']
            if config.get('learning_rate'):
                paths.append(ROOT / 'scripts/learning_rate.py')
            for path in paths:
                if archive.read(str(path.relative_to(ROOT))) != path.read_bytes():
                    raise ValueError(f'Reference training source differs: {path}')
            # The fixed-LR control predates the optional batch-LR callback.
            # The cosine-LR control must have exactly the current runner.
            if config.get('learning_rate') and archive.read('scripts/experiment.py') != (ROOT / 'scripts/experiment.py').read_bytes():
                raise ValueError('Cosine-LR reference runner differs')
        rows = [json.loads(line) for line in (reference / 'steps.jsonl').read_text().splitlines()]
        summarize_updates(rows, 800)
        print(f'Preflight: {name}: 2 epochs × 400 batches × 128; matched {reference.name}', flush=True)
    if len(signatures) != 1:
        raise ValueError('Four-way data manifests differ')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight', action='store_true')
    cli = parser.parse_args()
    preflight()
    if cli.preflight:
        return
    suite = ROOT / 'results' / ('sgd_temperature_matrix_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:6])
    suite.mkdir(parents=True)
    state = dict(status='running', suite_dir=str(suite), started_utc=datetime.now(timezone.utc).isoformat(),
                 comparison_variable='temperature_and_learning_rate_schedule',
                 runs=[dict(run_dir=str(r), status='completed', reused=True) for r in REFERENCES],
                 historical_control_note='Fixed-LR control predates optional batch-LR callback; all bimodal source, temperature scheduler, packages, paired settings, and data verified. Cosine-LR control uses identical runner.')

    def save():
        (suite / 'suite.json').write_text(json.dumps(state, indent=2))

    print('Suite:', suite, flush=True)
    save()
    try:
        for name in CONFIGS:
            record = dict(config=str(ROOT / 'configs' / name), status='running', reused=False)
            state['runs'].append(record)
            save()
            with subprocess.Popen([sys.executable, '-u', str(ROOT / 'scripts/experiment.py'),
                                   record['config']], cwd=ROOT, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, bufsize=1) as child:
                for line in child.stdout:
                    print(line, end='', flush=True)
                    if line.startswith('Run: '):
                        record['run_dir'] = line.strip()[5:]
                        save()
                record['exit_code'] = child.wait()
            record['status'] = 'completed' if record['exit_code'] == 0 else 'failed'
            save()
            if record['exit_code']:
                raise RuntimeError(f'{name} failed; see launch log')
        runs = [Path(row['run_dir']) for row in state['runs']]
        state['update_checks'] = []
        manifests = set()
        for run in runs:
            manifests.add(digest(json.loads((run / 'data_manifest.json').read_text())))
            rows = [json.loads(line) for line in (run / 'steps.jsonl').read_text().splitlines()]
            state['update_checks'].append(dict(run_id=run.name, **summarize_updates(rows, 800)))
        if len(manifests) != 1:
            raise ValueError('Final manifests differ')
        state['comparison_plot'] = str(plot(runs, suite / 'comparison',
            notice='SGD: fixed vs cosine LR × fixed vs cosine temperature; fixed-temperature controls reused'))
        state['status'] = 'completed_with_warnings' if any(r['skipped_updates'] for r in state['update_checks']) else 'completed'
        print('Four-way comparison:', state['comparison_plot'], flush=True)
    except BaseException as error:
        state.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=str(error))
        raise
    finally:
        state['finished_utc'] = datetime.now(timezone.utc).isoformat()
        save()


if __name__ == '__main__':
    main()
