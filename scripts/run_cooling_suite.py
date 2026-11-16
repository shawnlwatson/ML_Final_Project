#!/usr/bin/env python3
"""Run the three matched 2-epoch/20-batch cooling experiments sequentially."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]


def main():
    configs = ['cooling_control.yaml', 'cooling_linear.yaml', 'cooling_cosine.yaml']
    suite = ROOT / 'results' / ('cooling_suite_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
                                + '_' + uuid.uuid4().hex[:6])
    suite.mkdir(parents=True)
    state = {'status': 'running', 'runs': [], 'suite_dir': str(suite)}
    path = suite / 'suite.json'

    def save():
        path.write_text(json.dumps(state, indent=2))

    print('Suite:', suite, flush=True)
    save()
    try:
        for config in configs:
            record = {'config': config, 'status': 'running'}
            state['runs'].append(record)
            save()
            print(f'\n=== {config} ===', flush=True)
            with subprocess.Popen([sys.executable, '-u', str(ROOT / 'scripts/experiment.py'),
                                   str(ROOT / 'configs' / config)], cwd=ROOT,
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
        for rows in step_rows:
            if len(rows) != 40 or any(r['optimizer_step_skipped'] for r in rows):
                raise RuntimeError('A run did not complete 40 successful optimizer updates')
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
        save()


if __name__ == '__main__':
    main()
