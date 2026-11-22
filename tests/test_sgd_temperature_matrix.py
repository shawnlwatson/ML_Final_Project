import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'bimodal_exps'))
from experiment import load_config
from run_sgd_temperature_matrix import CONFIGS, matched_except_temperature


class TemperatureMatrixTests(unittest.TestCase):
    def test_pairs_change_only_temperature(self):
        controls = ['sgd_constant_lr_0p01_400.yaml', 'sgd_batch_cosine_lr_0p01_400.yaml']
        for fresh, control in zip(CONFIGS, controls):
            config = load_config(ROOT / 'configs' / fresh)
            matched_except_temperature(config, load_config(ROOT / 'configs' / control))
            self.assertEqual(config['temperature']['start'], .03)
            self.assertEqual(config['temperature']['end'], .005)
            self.assertEqual(config['subset']['train'], 51200)
            self.assertEqual(config['training']['epochs'], 2)
            changed = copy.deepcopy(config)
            changed['training']['momentum'] = .8
            with self.assertRaises(ValueError):
                matched_except_temperature(config, changed)
