#!/usr/bin/env python3
"""Run matched cooling experiments sequentially and verify their comparison."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def expected_updates(config, manifest):
    return config['training']['epochs'] * manifest['training_batches_per_epoch']


def summarize_updates(rows, expected):
    if len(rows) != expected:
        raise RuntimeError(f'Expected {expected} attempted batches, found {len(rows)}')
    skipped = [r['step'] for r in rows if r.get('optimizer_step_skipped', False)]
    return {'attempted_batches': len(rows), 'successful_updates': len(rows) - len(skipped),
            'skipped_updates': len(skipped), 'skipped_steps': skipped}


def validate_lr_sweep(configs):
    """An LR sweep must change only the initial LR and experiment name."""
    import copy
    controls = []
    for config in configs:
        normalized = copy.deepcopy(config)
        normalized.pop('name')
        lr = normalized['training'].pop('lr')
        if not isinstance(lr, (int, float)) or isinstance(lr, bool) or not __import__('math').isfinite(lr) or lr <= 0:
            raise ValueError('Learning rate must be finite and positive')
        controls.append(normalized)
    if any(config != controls[0] for config in controls[1:]):
        raise ValueError('Learning-rate sweep must keep all other settings identical')


def validate_optimizer_comparison(configs):
    import copy
    controls = []
    for config in configs:
        normalized = copy.deepcopy(config)
        normalized.pop('name')
        for key in ('opt', 'hypergrad_lr', 'hyper_min_lr', 'hyper_max_lr'):
            normalized['training'].pop(key, None)
        controls.append(normalized)
    if any(config != controls[0] for config in controls[1:]):
        raise ValueError('Optimizer comparison must keep initial LR and all non-optimizer settings identical')


def validate_reference(run, protocol_sha256):
    """Reuse measured results only when protocol, training source, and packages match."""
    import importlib.metadata
    metadata = json.loads((run / 'metadata.json').read_text())
    if metadata['status'] != 'completed' or metadata.get('operation', 'training') != 'training':
        raise ValueError(f'{run}: reference must be a completed training run')
    if metadata['protocol_sha256'] != protocol_sha256:
        raise ValueError(f'{run}: reference data/evaluation protocol or budget differs')
    with zipfile.ZipFile(run / 'source.zip') as archive:
        paths = [str(p.relative_to(ROOT)) for p in (ROOT / 'bimodal_exps').rglob('*.py')]
        paths += ['scripts/experiment.py', 'scripts/temperature.py']
        for name in paths:
            if archive.read(name) != (ROOT / name).read_bytes():
                raise ValueError(f'{run}: training source changed: {name}')
    packages = {f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions()}
    if packages != set((run / 'packages.txt').read_text().splitlines()):
        raise ValueError(f'{run}: installed packages differ from the reference')
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configs', nargs='+', default=[
        'cooling_control.yaml', 'cooling_linear.yaml', 'cooling_cosine.yaml'],
        help='Config filenames relative to configs/, or absolute paths')
    parser.add_argument('--name', default='cooling_suite', help='Suite directory prefix')
    parser.add_argument('--preflight', action='store_true', help='Validate all configurations and data, then exit')
    parser.add_argument('--reuse-runs', nargs='+', type=Path, default=[],
                        help='Completed matching run directories to compare without retraining')
    parser.add_argument('--vary-learning-rate', action='store_true',
                        help='Allow LR histories to differ; verify all other settings are matched')
    parser.add_argument('--vary-optimizer', action='store_true',
                        help='Compare fresh optimizers with matched initial LR and all other settings')
    cli = parser.parse_args()
    if cli.vary_learning_rate and cli.vary_optimizer:
        parser.error('Choose one comparison variable')
    if not cli.name.replace('_', '').replace('-', '').isalnum():
        parser.error('--name must use letters, digits, underscores, or hyphens')
    if len(cli.configs) + len(cli.reuse_runs) < 2:
        parser.error('A comparison suite requires at least two configurations')
    configs = [Path(c) if Path(c).is_absolute() else ROOT / 'configs' / c for c in cli.configs]
    # Fail early before spending hours on a run whose peer has invalid paths/settings.
    from experiment import load_config, prepare, digest
    resolved = [load_config(c) for c in configs]
    if cli.vary_learning_rate:
        if cli.reuse_runs:
            parser.error('LR sweep mode requires explicit fresh configs, without reused references')
        validate_lr_sweep(resolved)
    if cli.vary_optimizer:
        if cli.reuse_runs:
            parser.error('Optimizer comparison mode requires fresh configs')
        validate_optimizer_comparison(resolved)
    prepared = [prepare(c) for c in resolved]
    if len({digest(p[7]) for p in prepared}) != 1:
        raise ValueError('Suite configurations must share the same data/evaluation protocol and budget')
    from result_paths import resolve_result
    references = [resolve_result(r) for r in cli.reuse_runs]
    for reference in references:
        validate_reference(reference, digest(prepared[0][7]))
        print(f'Reusing completed reference: {reference.name}', flush=True)
    for config, p in zip(configs, prepared):
        print(f'Preflight: {config.name}: {len(p[3])} training pairs, '
              f'{p[6]["training_batches_per_epoch"]} batches/epoch, {p[0].epochs} epochs', flush=True)
    if cli.preflight:
        return
    # prepare imports torch/torchvision, so do not retain dataset/config objects
    # while the GPU child processes run.
    del prepared, p, resolved
    suite = ROOT / 'results' / (cli.name + '_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
                                + '_' + uuid.uuid4().hex[:6])
    suite.mkdir(parents=True)
    state = {'status': 'running',
             'runs': [{'run_dir': str(r), 'status': 'completed', 'reused': True, 'exit_code': 0}
                      for r in references], 'suite_dir': str(suite),
             'comparison_variable': 'optimizer' if cli.vary_optimizer else ('learning_rate' if cli.vary_learning_rate else 'temperature'),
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
        state['update_checks'] = []
        state['warnings'] = []
        for run, rows in zip(runs, step_rows):
            config = yaml.safe_load((run / 'config.yaml').read_text())
            manifest = json.loads((run / 'data_manifest.json').read_text())
            expected = expected_updates(config, manifest)
            updates = summarize_updates(rows, expected)
            state['update_checks'].append({'run_id': run.name, **updates})
            if updates['skipped_updates']:
                warning = f'{run.name}: {updates["skipped_updates"]} AMP-skipped updates; {updates["successful_updates"]}/{expected} updates executed'
                state['warnings'].append(warning)
                print('Warning:', warning, flush=True)
        if not (cli.vary_learning_rate or cli.vary_optimizer) and any([r['lr'] for r in rows] != [r['lr'] for r in step_rows[0]] for rows in step_rows[1:]):
            raise RuntimeError('Suite learning-rate histories differ')
        plot(runs, suite / 'comparison')
        state['status'] = 'completed_with_warnings' if state['warnings'] else 'completed'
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
