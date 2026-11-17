#!/usr/bin/env python3
"""Run matched cooling experiments sequentially and verify their comparison."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]


def expected_updates(config, manifest):
    return config['training']['epochs'] * manifest['training_batches_per_epoch']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configs', nargs='+', default=[
        'cooling_control.yaml', 'cooling_linear.yaml', 'cooling_cosine.yaml'],
        help='Config filenames relative to configs/, or absolute paths')
    parser.add_argument('--name', default='cooling_suite', help='Suite directory prefix')
    parser.add_argument('--preflight', action='store_true', help='Validate all configurations and data, then exit')
    cli = parser.parse_args()
    if not cli.name.replace('_', '').replace('-', '').isalnum():
        parser.error('--name must use letters, digits, underscores, or hyphens')
    if len(cli.configs) < 2:
        parser.error('A comparison suite requires at least two configurations')
    configs = [Path(c) if Path(c).is_absolute() else ROOT / 'configs' / c for c in cli.configs]
    # Fail early before spending hours on a run whose peer has invalid paths/settings.
    from experiment import load_config, prepare, digest
    prepared = [prepare(load_config(c)) for c in configs]
    if len({digest(p[7]) for p in prepared}) != 1:
        raise ValueError('Suite configurations must share the same data/evaluation protocol and budget')
    for config, p in zip(configs, prepared):
        print(f'Preflight: {config.name}: {len(p[3])} training pairs, '
              f'{p[6]["training_batches_per_epoch"]} batches/epoch, {p[0].epochs} epochs', flush=True)
    if cli.preflight:
        return
    # prepare imports torch/torchvision, so do not retain dataset/config objects
    # while the GPU child processes run.
    del prepared, p
    suite = ROOT / 'results' / (cli.name + '_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
                                + '_' + uuid.uuid4().hex[:6])
    suite.mkdir(parents=True)
    state = {'status': 'running', 'runs': [], 'suite_dir': str(suite),
             'started_utc': datetime.now(timezone.utc).isoformat()}
    path = suite / 'suite.json'

    def save():
        path.write_text(json.dumps(state, indent=2))

    print('Suite:', suite, flush=True)
    save()
    try:
        for config in configs:
            record = {'config': str(config), 'status': 'running'}
            state['runs'].append(record)
            save()
            print(f'\n=== {config} ===', flush=True)
            with subprocess.Popen([sys.executable, '-u', str(ROOT / 'scripts/experiment.py'),
                                   str(config)], cwd=ROOT,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, bufsize=1) as child:
                for line in child.stdout:
                    print(line, end='', flush=True)
                    if line.startswith('Run: '):
                        record['run_dir'] = line.strip()[5:]
                        save()
                code = child.wait()
            record.update(status='completed' if code == 0 else 'failed', exit_code=code)
            save()
            if code:
                raise RuntimeError(f'{config} failed; inspect its console.log before rerunning the suite')
        from plot_results import plot
        runs = [Path(r['run_dir']) for r in state['runs']]
        # Verify matched data and learning-rate histories before summarizing.
        manifests = [(r / 'data_manifest.json').read_text() for r in runs]
        if len(set(manifests)) != 1:
            raise RuntimeError('Suite data manifests differ')
        step_rows = [[json.loads(line) for line in (r / 'steps.jsonl').read_text().splitlines()]
                     for r in runs]
        import yaml
        for run, rows in zip(runs, step_rows):
            config = yaml.safe_load((run / 'config.yaml').read_text())
            manifest = json.loads((run / 'data_manifest.json').read_text())
            expected = expected_updates(config, manifest)
            if len(rows) != expected or any(r['optimizer_step_skipped'] for r in rows):
                raise RuntimeError(f'{run.name} did not complete {expected} successful optimizer updates')
        if any([r['lr'] for r in rows] != [r['lr'] for r in step_rows[0]] for rows in step_rows[1:]):
            raise RuntimeError('Suite learning-rate histories differ')
        plot(runs, suite / 'comparison')
        state['status'] = 'completed'
        state['comparison_plot'] = str(suite / 'comparison/overview.png')
        print('Comparison:', state['comparison_plot'], flush=True)
    except BaseException as error:
        state.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=str(error))
        raise
    finally:
        state['finished_utc'] = datetime.now(timezone.utc).isoformat()
        save()


if __name__ == '__main__':
    main()
