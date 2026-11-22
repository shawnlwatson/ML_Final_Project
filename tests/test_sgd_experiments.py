from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'bimodal_exps'))
from experiment import load_config, build_args


class SGDExperimentTests(unittest.TestCase):
    def test_pair_is_matched_except_temperature_and_name(self):
        fixed = load_config(ROOT / 'configs/sgd_fixed_0p01.yaml')
        cosine = load_config(ROOT / 'configs/sgd_cosine_0p03_0p005.yaml')
        for config in (fixed, cosine):
            self.assertEqual(config['seed'], 42)
            self.assertEqual(config['data_seed'], 42)
            self.assertEqual(config['subset'], {'train': 51200, 'coco': 1000, 'imagenet': 5000})
            self.assertEqual(config['training']['ita_type'], 'sogclr')
            self.assertEqual(config['training']['epochs'], 2)
            self.assertEqual(config['training']['batch_size_train'], 128)
            self.assertEqual(config['training']['opt'], 'sgd')
            config.pop('name')
            config.pop('temperature')
            config['training'].pop('temp')
        self.assertEqual(fixed, cosine)

    def test_factory_constructs_sgd_with_nesterov_and_updates_parameters(self):
        import torch
        from optim import create_optimizer
        args = build_args(load_config(ROOT / 'configs/sgd_fixed_0p01.yaml'))
        model = torch.nn.Linear(4, 2)
        optimizer = create_optimizer(args, model)
        self.assertIsInstance(optimizer, torch.optim.SGD)
        self.assertEqual(optimizer.defaults['lr'], 0.01)
        self.assertEqual(optimizer.defaults['momentum'], 0.9)
        self.assertTrue(optimizer.defaults['nesterov'])
        self.assertEqual([g['weight_decay'] for g in optimizer.param_groups], [0.0, 0.02, args.wd_temp_net])
        before = model.weight.detach().clone()
        model(torch.ones(2, 4)).square().mean().backward()
        optimizer.step()
        self.assertFalse(torch.equal(before, model.weight.detach()))
        self.assertIn('momentum_buffer', optimizer.state[model.weight])

    def test_sgd_labels_remain_identifiable(self):
        from plot_results import experiment_label
        self.assertEqual(experiment_label(load_config(ROOT / 'configs/sgd_fixed_0p01.yaml')), 'sgd_fixed_0.01 (lr=0.01, m=0.9)')
        self.assertEqual(experiment_label(load_config(ROOT / 'configs/sgd_cosine_0p03_0p005.yaml')),
                         'sgd_cosine_0.03_0.005 (lr=0.01, m=0.9)')

    def test_short_lr_sweep_guard_isolates_learning_rate(self):
        import copy
        from run_cooling_suite import validate_lr_sweep
        first = load_config(ROOT / 'configs/sgd_lr_short.yaml')
        second = copy.deepcopy(first)
        second['name'] = 'different_lr'
        second['training']['lr'] = 0.003
        validate_lr_sweep([first, second])
        second['training']['momentum'] = 0.8
        with self.assertRaises(ValueError):
            validate_lr_sweep([first, second])
        self.assertEqual(first['subset'], {'train': 2560, 'coco': 128, 'imagenet': 1000})

    def test_selected_lr_configs_and_labels_are_distinct(self):
        from run_cooling_suite import validate_lr_sweep
        from plot_results import experiment_label
        tokens = ['0p001', '0p003', '0p01', '0p03']
        configs = [load_config(ROOT / f'configs/sgd_lr_{token}_short.yaml') for token in tokens]
        self.assertEqual([c['training']['lr'] for c in configs], [0.001, 0.003, 0.01, 0.03])
        validate_lr_sweep(configs)
        self.assertEqual(len({experiment_label(c) for c in configs}), 4)
        for config in configs:
            self.assertEqual(config['temperature'], {'schedule': 'fixed', 'start': 0.01,
                                                      'end': 0.01, 'history_policy': 'retain_ema'})

    def test_skipped_amp_update_is_counted_without_hiding_finished_run(self):
        from run_cooling_suite import summarize_updates
        rows = [{'step': step, 'optimizer_step_skipped': step == 4} for step in range(1, 41)]
        result = summarize_updates(rows, 40)
        self.assertEqual(result, {'attempted_batches': 40, 'successful_updates': 39,
                                  'skipped_updates': 1, 'skipped_steps': [4]})
        with self.assertRaises(RuntimeError):
            summarize_updates(rows[:-1], 40)

    def test_medium_lr_sweep_has_matched_200_batch_budget(self):
        from run_cooling_suite import validate_lr_sweep, expected_updates
        configs = [load_config(ROOT / f'configs/sgd_lr_{token}_medium.yaml')
                   for token in ('0p003', '0p01', '0p03')]
        self.assertEqual([c['training']['lr'] for c in configs], [0.003, 0.01, 0.03])
        validate_lr_sweep(configs)
        for config in configs:
            self.assertEqual(config['subset'], {'train': 12800, 'coco': 1000, 'imagenet': 5000})
            self.assertEqual(config['seed'], 42)
            self.assertEqual(config['data_seed'], 42)
            self.assertEqual(config['training']['batch_size_train'], 128)
            self.assertEqual(config['training']['momentum'], 0.9)
            self.assertEqual(config['temperature']['schedule'], 'fixed')
            self.assertEqual(config['temperature']['start'], 0.01)
            self.assertEqual(expected_updates(config, {'training_batches_per_epoch': 100}), 200)


if __name__ == '__main__':
    unittest.main()
