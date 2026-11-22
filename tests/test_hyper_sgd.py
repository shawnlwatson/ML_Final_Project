import copy
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'bimodal_exps'))
sys.path.insert(0, str(ROOT / 'scripts'))
from optim.hyper_sgd import HypergradientSGD


class HypergradientSGDTests(unittest.TestCase):
    def test_beta_zero_matches_pytorch_sgd_for_grouped_decay_and_momentum(self):
        for momentum, nesterov, dampening in [(0., False, 0.), (0.9, True, 0.), (0.9, False, 0.2)]:
            left = [torch.nn.Parameter(torch.tensor([1., -2.], dtype=torch.float64)),
                    torch.nn.Parameter(torch.tensor([3.], dtype=torch.float64))]
            right = [torch.nn.Parameter(p.detach().clone()) for p in left]
            groups = lambda params: [{'params': [params[0]], 'weight_decay': 0.02},
                                      {'params': [params[1]], 'weight_decay': 0.}]
            settings = dict(lr=0.03, momentum=momentum, nesterov=nesterov, dampening=dampening)
            ours = HypergradientSGD(groups(left), hypergrad_lr=0, **settings)
            reference = torch.optim.SGD(groups(right), foreach=False, **settings)
            for _ in range(4):
                for p in left + right:
                    p.grad = p.detach().square() + 0.1
                ours.step()
                reference.step()
                for a, b in zip(left, right):
                    torch.testing.assert_close(a, b, rtol=1e-13, atol=1e-13)

    def test_nesterov_hypergradient_matches_finite_difference(self):
        p = torch.nn.Parameter(torch.tensor([2.], dtype=torch.float64))
        opt = HypergradientSGD([p], lr=0.1, momentum=0.9, weight_decay=0.1,
                              hypergrad_lr=0.001, max_lr=0.2)
        p.grad = p.detach().clone()
        opt.step()
        torch.testing.assert_close(p, torch.tensor([2. - 0.1 * 2.2 * 1.9], dtype=torch.float64))
        p.grad = p.detach().clone()
        direction = 2.2 * 1.9
        objective = lambda alpha: 0.55 * (2. - alpha * direction)**2
        epsilon = 1e-6
        derivative = (objective(0.1 + epsilon) - objective(0.1 - epsilon)) / (2 * epsilon)
        opt.step()
        self.assertAlmostEqual(opt.last_hypergradient, -derivative, places=8)
        self.assertAlmostEqual(opt.hyper_lr, 0.1 - 0.001 * derivative, places=10)

    def test_bounds_and_reversal(self):
        p = torch.nn.Parameter(torch.tensor([1.]))
        opt = HypergradientSGD([p], lr=0.03, momentum=0, nesterov=False,
                              hypergrad_lr=1., min_lr=0.01, max_lr=0.1)
        p.grad = torch.ones_like(p)
        opt.step()
        opt.step()
        self.assertEqual(opt.hyper_lr, 0.1)
        self.assertTrue(opt.last_lr_clamped)
        p.grad = -torch.ones_like(p)
        opt.step()
        self.assertEqual(opt.hyper_lr, 0.01)

    def test_state_roundtrip_preserves_adaptive_lr_and_direction(self):
        p = torch.nn.Parameter(torch.tensor([1.], dtype=torch.float64))
        opt = HypergradientSGD([p], hypergrad_lr=1e-3)
        for _ in range(2):
            p.grad = p.detach().clone()
            opt.step()
        q = torch.nn.Parameter(p.detach().clone())
        restored = HypergradientSGD([q])
        restored.load_state_dict(copy.deepcopy(opt.state_dict()))
        p.grad, q.grad = p.detach().clone(), q.detach().clone()
        opt.step()
        restored.step()
        torch.testing.assert_close(p, q)
        self.assertEqual(opt.hyper_lr, restored.hyper_lr)
        self.assertEqual(opt.successful_steps, restored.successful_steps)

    def test_parameter_group_lr_scales(self):
        p = torch.nn.Parameter(torch.ones(1))
        q = torch.nn.Parameter(torch.ones(1))
        opt = HypergradientSGD([{'params': [p], 'lr': 0.1}, {'params': [q], 'lr': 0.05}],
                              lr=0.1, momentum=0, nesterov=False, hypergrad_lr=0)
        p.grad, q.grad = torch.ones(1), torch.ones(1)
        opt.step()
        torch.testing.assert_close(p, torch.tensor([0.9]))
        torch.testing.assert_close(q, torch.tensor([0.95]))

    def test_nonfinite_gradient_leaves_lr_weights_and_history_unchanged(self):
        p = torch.nn.Parameter(torch.ones(1))
        opt = HypergradientSGD([p])
        p.grad = torch.tensor([float('inf')])
        with self.assertRaises(FloatingPointError):
            opt.step()
        self.assertEqual(opt.hyper_lr, 0.03)
        self.assertEqual(opt.successful_steps, 0)
        self.assertEqual(float(p), 1.)
        self.assertEqual(len(opt.state), 0)

    def test_scheduler_guard_and_matched_configs(self):
        from experiment import load_config, build_args, prepare
        from optim import create_optimizer
        from scheduler import create_scheduler
        from run_cooling_suite import validate_optimizer_comparison
        control = load_config(ROOT / 'configs/sgd_constant_lr_0p03_medium.yaml')
        adaptive = load_config(ROOT / 'configs/hyper_sgd_fixed_0p01_medium.yaml')
        validate_optimizer_comparison([control, adaptive])
        args = build_args(adaptive)
        model = torch.nn.Linear(2, 1)
        opt = create_optimizer(args, model)
        self.assertIsInstance(opt, HypergradientSGD)
        self.assertIsNone(create_scheduler(args, opt)[0])
        args.sched = 'cosine'
        with self.assertRaises(ValueError):
            create_scheduler(args, opt)
        adaptive['training']['sched'] = 'cosine'
        with self.assertRaisesRegex(ValueError, 'requires sched=none'):
            prepare(adaptive)


if __name__ == '__main__':
    unittest.main()
