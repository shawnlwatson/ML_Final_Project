import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'bimodal_exps'))
from learning_rate import cosine_lr, validate_batch_lr
from experiment import load_config, build_args
from run_cooling_suite import validate_lr_sweep


class BatchLRTests(unittest.TestCase):
    def test_endpoints_monotonic_and_no_epoch_restart(self):
        for start in (.003, .01):
            values = [cosine_lr(start, .0001, step, 800) for step in range(800)]
            self.assertAlmostEqual(values[0], start)
            self.assertAlmostEqual(values[-1], .0001)
            self.assertTrue(all(a >= b for a, b in zip(values, values[1:])))
            self.assertAlmostEqual((values[399] + values[400]) / 2, (start + .0001) / 2)
            self.assertLess(values[400], values[399])

    def test_configs_and_external_scheduler_guard(self):
        configs = [load_config(ROOT / 'configs' / name) for name in (
            'sgd_batch_cosine_lr_0p003_400.yaml', 'sgd_batch_cosine_lr_0p01_400.yaml')]
        validate_lr_sweep(configs)
        for config in configs:
            args = build_args(config)
            validate_batch_lr(config, args)
            args.sched = 'cosine'
            with self.assertRaises(ValueError):
                validate_batch_lr(config, args)

    def test_invalid_endpoints_or_steps(self):
        for end in (0, -.001, .02, float('nan')):
            with self.assertRaises(ValueError):
                cosine_lr(.01, end, 0, 800)
        with self.assertRaises(ValueError):
            cosine_lr(.01, .0001, 800, 800)
