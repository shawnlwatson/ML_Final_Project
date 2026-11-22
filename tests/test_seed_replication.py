import json
from pathlib import Path
import sys
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from experiment import data_selection_seed, load_config, select_indices
from run_seed_replication import comparable_settings, execution_ast


class SeedReplicationTests(unittest.TestCase):
    def test_data_seed_defaults_to_training_seed_and_can_be_frozen(self):
        self.assertEqual(data_selection_seed({'seed': 82}), 82)
        self.assertEqual(data_selection_seed({'seed': 82, 'data_seed': 42}), 42)
        self.assertEqual(select_indices(100, 20, data_selection_seed({'seed': 82, 'data_seed': 42})),
                         select_indices(100, 20, 42))
        for value in (True, -1, 2**32, None):
            with self.assertRaises(ValueError):
                data_selection_seed({'seed': 82, 'data_seed': value})

    def test_replication_changes_only_training_seed_and_run_name(self):
        old = load_config(ROOT / 'configs/cosine_0p03_0p005.yaml')
        new = load_config(ROOT / 'configs/cosine_0p03_0p005_seed82.yaml')
        self.assertEqual(new['seed'], 82)
        self.assertEqual(data_selection_seed(old), data_selection_seed(new))
        self.assertEqual(comparable_settings(old), comparable_settings(new))

    def test_source_guard_permits_selection_plumbing_but_detects_execution_change(self):
        old = 'def prepare(c): return c["seed"]\ndef execute(c): return c["seed"]\n'
        new = 'def data_selection_seed(c): return c.get("data_seed",c["seed"])\ndef prepare(c): return data_selection_seed(c)\ndef execute(c): return c["seed"]\n'
        self.assertEqual(execution_ast(old), execution_ast(new))
        self.assertNotEqual(execution_ast(old), execution_ast(new.replace('def execute(c): return c["seed"]', 'def execute(c): return 42')))

    def test_cross_seed_plot_requires_identical_data_and_explicit_mode(self):
        from plot_results import plot, experiment_label
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = []
            for seed in (42, 82):
                folder = root / str(seed)
                folder.mkdir()
                config = load_config(ROOT / 'configs/cosine_0p03_0p005_seed82.yaml')
                config['seed'] = seed
                metadata = {'protocol_sha256': str(seed), 'status': 'completed',
                            'protocol': {'seed': seed, 'epochs': 2, 'manifest_sha256': 'same'}}
                (folder / 'metadata.json').write_text(json.dumps(metadata))
                (folder / 'data_manifest.json').write_text(json.dumps({'train_indices': [1, 2]}))
                (folder / 'config.yaml').write_text(yaml.safe_dump(config))
                runs.append(folder)
            with self.assertRaises(ValueError):
                plot(runs, root / 'default')
            plot(runs, root / 'comparison', compare_seeds=True)
            summary = json.loads((root / 'comparison/summary.json').read_text())
            self.assertEqual([row['training_seed'] for row in summary], [42, 82])
            self.assertEqual(summary[1]['experiment'], 'cosine_0.03_0.005 (seed 82)')
            (runs[1] / 'data_manifest.json').write_text(json.dumps({'train_indices': [3, 4]}))
            with self.assertRaisesRegex(ValueError, 'identical selected examples'):
                plot(runs, root / 'different_data', compare_seeds=True)


if __name__ == '__main__':
    unittest.main()
