import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from temperature import temperature_at_step, validate_schedule


class TemperatureTests(unittest.TestCase):
    def config(self, schedule):
        return {'schedule': schedule, 'start': 0.01,
                'end': 0.01 if schedule == 'fixed' else 0.005, 'history_policy': 'retain_ema'}

    def test_endpoints_and_monotonic_cooling(self):
        for schedule in ('fixed', 'linear', 'cosine'):
            config = self.config(schedule)
            validate_schedule(config, 0.01)
            values = [temperature_at_step(config, s, 40) for s in range(40)]
            self.assertEqual(values[0], config['start'])
            self.assertAlmostEqual(values[-1], config['end'])
            self.assertTrue(all(a >= b > 0 for a, b in zip(values, values[1:])))

    def test_linear_and_cosine_are_distinct_between_same_endpoints(self):
        linear = temperature_at_step(self.config('linear'), 10, 40)
        cosine = temperature_at_step(self.config('cosine'), 10, 40)
        self.assertGreater(cosine, linear)
        self.assertAlmostEqual(cosine, 0.005 + 0.005 * (1 + math.cos(math.pi * 10 / 39)) / 2)

    def test_no_restart_at_second_epoch(self):
        for schedule in ('linear', 'cosine'):
            before = temperature_at_step(self.config(schedule), 19, 40)
            after = temperature_at_step(self.config(schedule), 20, 40)
            self.assertLess(after, before)
            self.assertLess(after, 0.01)

    def test_invalid_temperature_rejected(self):
        for end in (0, -1, float('nan'), float('inf'), 0.02, True):
            config = self.config('linear')
            config['end'] = end
            with self.assertRaises(ValueError):
                validate_schedule(config, 0.01)
        with self.assertRaises(ValueError):
            temperature_at_step(self.config('linear'), 40, 40)

    def test_800_step_cosine_cools_across_epoch_boundary(self):
        settings = self.config('cosine')
        values = [temperature_at_step(settings, step, 800) for step in range(800)]
        self.assertEqual(values[0], 0.01)
        self.assertAlmostEqual(values[-1], 0.005)
        self.assertGreater(values[399], values[400])
        self.assertAlmostEqual(sum(values) / len(values), 0.0075)

    def test_suite_verification_uses_actual_budget(self):
        from run_cooling_suite import expected_updates
        self.assertEqual(expected_updates({'training': {'epochs': 2}},
                                          {'training_batches_per_epoch': 400}), 800)
        self.assertEqual(expected_updates({'training': {'epochs': 2}},
                                          {'training_batches_per_epoch': 20}), 40)

    def test_larger_pair_differs_only_in_name_and_temperature(self):
        from experiment import load_config
        import copy
        root = Path(__file__).resolve().parents[1]
        fixed = load_config(root / 'configs/cooling_control_400.yaml')
        cosine = load_config(root / 'configs/cooling_cosine_400.yaml')
        self.assertEqual(fixed['subset'], {'train': 51200, 'coco': 1000, 'imagenet': 5000})
        self.assertEqual(fixed['training']['epochs'], 2)
        self.assertEqual(fixed['training']['batch_size_train'], 128)
        left, right = copy.deepcopy(fixed), copy.deepcopy(cosine)
        for config in (left, right):
            config.pop('name')
            config.pop('temperature')
        self.assertEqual(left, right)

    def test_wider_cosine_endpoints_and_average(self):
        from experiment import load_config
        root = Path(__file__).resolve().parents[1]
        config = load_config(root / 'configs/cooling_cosine_wide_400.yaml')
        validate_schedule(config['temperature'], config['training']['temp'])
        values = [temperature_at_step(config['temperature'], s, 800) for s in range(800)]
        self.assertAlmostEqual(values[0], 0.015)
        self.assertAlmostEqual(values[-1], 0.0025)
        self.assertAlmostEqual(sum(values) / 800, 0.00875)
        self.assertTrue(all(a >= b > 0 for a, b in zip(values, values[1:])))

    def test_wider_cosine_preserves_other_training_settings(self):
        from experiment import load_config
        root = Path(__file__).resolve().parents[1]
        old = load_config(root / 'configs/cooling_cosine_400.yaml')
        new = load_config(root / 'configs/cooling_cosine_wide_400.yaml')
        for config in (old, new):
            config.pop('name')
            config.pop('temperature')
            config['training'].pop('temp')
        self.assertEqual(old, new)

    def test_reference_rejects_failed_or_mismatched_run(self):
        import tempfile
        import json
        from run_cooling_suite import validate_reference
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            metadata = {'status': 'failed', 'operation': 'training', 'protocol_sha256': 'same'}
            (path / 'metadata.json').write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, 'completed training run'):
                validate_reference(path, 'same')
            metadata['status'] = 'completed'
            (path / 'metadata.json').write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, 'protocol or budget differs'):
                validate_reference(path, 'different')

    def test_four_short_ranges_have_exact_endpoints_and_matched_settings(self):
        from experiment import load_config
        root = Path(__file__).resolve().parents[1]
        endpoints = [(0.015, 0.0025), (0.02, 0.002), (0.025, 0.001), (0.03, 0.0005)]
        controls = []
        for letter, (start, end) in zip('abcd', endpoints):
            config = load_config(root / f'configs/cosine_range_{letter}_short.yaml')
            self.assertEqual(config['subset'], {'train': 2560, 'coco': 128, 'imagenet': 1000})
            self.assertEqual(config['training']['epochs'], 2)
            self.assertEqual(config['training']['batch_size_train'], 128)
            self.assertEqual(config['training']['opt'], 'adamw')
            validate_schedule(config['temperature'], config['training']['temp'])
            values = [temperature_at_step(config['temperature'], s, 40) for s in range(40)]
            self.assertAlmostEqual(values[0], start)
            self.assertAlmostEqual(values[-1], end)
            self.assertAlmostEqual(sum(values)/40, (start+end)/2)
            self.assertTrue(all(a >= b > 0 for a, b in zip(values, values[1:])))
            config.pop('name')
            config.pop('temperature')
            config['training'].pop('temp')
            controls.append(config)
        self.assertTrue(all(c == controls[0] for c in controls))

    def test_cold_endpoints_keep_hard_negative_loss_and_gradients_finite(self):
        import torch
        from unittest.mock import patch
        from models.losses import SogCLR_Loss
        for start, end in [(0.015, 0.0025), (0.02, 0.002), (0.025, 0.001), (0.03, 0.0005)]:
            with patch.object(torch.Tensor, 'cuda', lambda tensor: tensor):
                criterion = SogCLR_Loss(N=4, world_size=1, bsz=4, temperature=start)
            # Deliberately misaligned pairs provide hard negatives with nonzero gradients.
            for epoch, temperature in enumerate((start, end)):
                criterion.temperature = temperature
                images = torch.eye(4, dtype=torch.float16, requires_grad=True)
                texts = torch.roll(torch.eye(4), shifts=1, dims=0).half().requires_grad_()
                ids = torch.arange(4)
                loss, _, _ = criterion(images, texts, ids, ids, epoch)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertTrue(torch.isfinite(images.grad).all())
                self.assertTrue(torch.isfinite(texts.grad).all())
                self.assertGreater(float(images.grad.abs().sum()), 0)

    def test_larger_extreme_run_preserves_wide_reference_settings(self):
        from experiment import load_config
        root = Path(__file__).resolve().parents[1]
        wide = load_config(root / 'configs/cooling_cosine_wide_400.yaml')
        extreme = load_config(root / 'configs/cooling_cosine_extreme_400.yaml')
        self.assertEqual(extreme['subset'], {'train': 51200, 'coco': 1000, 'imagenet': 5000})
        self.assertEqual(extreme['seed'], 42)
        self.assertEqual(extreme['training']['epochs'], 2)
        self.assertEqual(extreme['training']['batch_size_train'], 128)
        validate_schedule(extreme['temperature'], extreme['training']['temp'])
        self.assertAlmostEqual(temperature_at_step(extreme['temperature'], 0, 800), 0.03)
        self.assertAlmostEqual(temperature_at_step(extreme['temperature'], 799, 800), 0.0005)
        for config in (wide, extreme):
            config.pop('name')
            config.pop('temperature')
            config['training'].pop('temp')
        self.assertEqual(wide, extreme)

    def test_floor_configs_change_only_name_and_floor(self):
        from experiment import load_config
        root = Path(__file__).resolve().parents[1]
        reference = load_config(root / 'configs/cooling_cosine_extreme_400.yaml')
        reference.pop('name')
        reference['temperature'].pop('end')
        for suffix, end in [('0p0025', 0.0025), ('0p005', 0.005)]:
            config = load_config(root / f'configs/cosine_0p03_{suffix}.yaml')
            validate_schedule(config['temperature'], config['training']['temp'])
            self.assertAlmostEqual(temperature_at_step(config['temperature'], 0, 800), 0.03)
            self.assertAlmostEqual(temperature_at_step(config['temperature'], 799, 800), end)
            config.pop('name')
            config['temperature'].pop('end')
            self.assertEqual(config, reference)


if __name__ == '__main__':
    unittest.main()
