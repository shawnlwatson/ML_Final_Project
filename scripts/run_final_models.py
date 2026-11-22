#!/usr/bin/env python3
"""Prepare or run the audited full assignment pair; supports suite continuation."""
import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid
from experiment import ROOT, load_config, prepare, digest
from plot_results import plot
from run_cooling_suite import summarize_updates

CONFIGS = ['final_adamw_cosine_temp.yaml', 'final_sgd_cosine_temp.yaml']


def preflight():
    methods = json.loads((ROOT / 'reports/full_run_audit/methods_check.json').read_text())
    controls = []
    protocols = set()
    for name in CONFIGS:
        config = load_config(ROOT / 'configs' / name)
        if config != methods['configurations'][name]['config'] or not methods['sogclr_formula_ast_matches']:
            raise ValueError('Full-run config changed since the method audit; rerun audit_full_methods.py')
        prepared = prepare(config)
        if (len(prepared[3]), len(prepared[4]), len(prepared[5])) != (100000, 5000, 50000):
            raise ValueError('Full assignment dataset counts differ from audited inputs')
        if prepared[6]['training_batches_per_epoch'] != 781:
            raise ValueError('Expected 781 full batches per epoch, matching professor drop_last=True')
        protocols.add(digest(prepared[7]))
        control = copy.deepcopy(config)
        control.pop('name')
        for key in ('opt', 'lr'):
            control['training'].pop(key)
        controls.append(control)
        print(f'Preflight {name}: 100,000 pairs; 781 × 128 per epoch; 30 epochs; full validation', flush=True)
    if len(protocols) != 1 or controls[0] != controls[1]:
        raise ValueError('Final configurations differ beyond optimizer and initial LR')
    data = json.loads((ROOT / 'reports/full_run_audit/data_check.json').read_text())
    if data['failures'] or data['image_decode_checks'] != 155000 or data['manifest_sha256'] != digest(prepared[6]):
        raise ValueError('Data decode audit missing, failed, or inconsistent')
    gpu = json.loads((ROOT / 'reports/full_run_audit/gpu_check.json').read_text())
    if {r['optimizer'] for r in gpu} != {'adamw', 'sgd'} or any(r['synthetic_updates'] != 2 for r in gpu):
        raise ValueError('Both GPU checks must pass first')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight', action='store_true', help='No GPU training is started')
    parser.add_argument('--resume-suite', type=Path)
    cli = parser.parse_args()
    preflight()
    if cli.preflight:
        return
    if cli.resume_suite:
        suite = cli.resume_suite.resolve()
        state = json.loads((suite / 'suite.json').read_text())
        if state.get('status') == 'running' and Path(f'/proc/{state.get("pid", -1)}').exists():
            raise RuntimeError('Suite appears to be active; refusing duplicate execution')
    else:
        suite = ROOT / 'results' / ('full_assignment_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:6])
        suite.mkdir(parents=True)
        state = dict(started_utc=datetime.now(timezone.utc).isoformat(), suite_dir=str(suite),
                     expected_batches_per_run=23430, evaluation='Full provided validation; hidden tests unavailable',
                     runs=[dict(config=str(ROOT / 'configs' / name), status='pending') for name in CONFIGS])
    state.update(status='running', pid=os.getpid())

    def save():
        (suite / 'suite.json').write_text(json.dumps(state, indent=2))

    save()
    print('Suite:', suite, flush=True)
    try:
        for record in state['runs']:
            if record['status'] == 'completed':
                continue
            command = [sys.executable, '-u', str(ROOT / 'scripts/experiment.py'), record['config']]
            if record.get('run_dir'):
                run = Path(record['run_dir'])
                metadata = json.loads((run / 'metadata.json').read_text())
                if (Path(metadata['checkpoint_dir']) / 'resume_last.pth').exists():
                    command += ['--resume', str(run)]
                else:
                    record.setdefault('attempts_without_epoch_checkpoint', []).append(str(run))
            record['status'] = 'running'
            save()
            with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, bufsize=1) as child:
                for line in child.stdout:
                    print(line, end='', flush=True)
                    if line.startswith('Run: '):
                        record['run_dir'] = line.strip()[5:]
                        save()
                record['exit_code'] = child.wait()
            record['status'] = 'completed' if record['exit_code'] == 0 else 'failed'
            save()
            if record['exit_code']:
                raise RuntimeError('Full run failed; inspect logs, then use --resume-suite')
        runs = [Path(row['run_dir']) for row in state['runs']]
        state['update_checks'] = []
        for run in runs:
            rows = [json.loads(line) for line in (run / 'steps.jsonl').read_text().splitlines()]
            state['update_checks'].append(dict(run_id=run.name, **summarize_updates(rows, 23430)))
        state['comparison_plot'] = str(plot(runs, suite / 'comparison'))
        state['status'] = 'completed_with_warnings' if any(row['skipped_updates'] for row in state['update_checks']) else 'completed'
    except BaseException as error:
        state.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=str(error))
        raise
    finally:
        state['updated_utc'] = datetime.now(timezone.utc).isoformat()
        save()


if __name__ == '__main__':
    main()
