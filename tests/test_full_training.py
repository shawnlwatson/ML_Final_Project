import copy
from pathlib import Path
import random
import sys
import tempfile
import unittest
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'bimodal_exps'))
from checkpoint_bn import preserve_checkpoint_batchnorm
from training_state import capture, restore, atomic_save
from experiment import load_config, build_args


class FullTrainingTests(unittest.TestCase):
    def test_checkpoint_replay_preserves_batchnorm_outputs_gradients_and_buffers(self):
        import timm
        torch.set_num_threads(2)
        torch.manual_seed(12)
        reference = timm.create_model('resnet50', pretrained=False, num_classes=4).train()
        checkpointed = copy.deepcopy(reference)
        checkpointed.set_grad_checkpointing(True)
        preserve_checkpoint_batchnorm(checkpointed)
        inputs = torch.randn(2, 3, 32, 32)
        for _ in range(2):
            reference.zero_grad(); checkpointed.zero_grad()
            left, right = reference(inputs), checkpointed(inputs)
            torch.testing.assert_close(left, right)
            left.square().sum().backward(); right.square().sum().backward()
            for (name, a), (_, b) in zip(reference.named_parameters(), checkpointed.named_parameters()):
                torch.testing.assert_close(a.grad, b.grad, rtol=2e-4, atol=2e-5, msg=name)
            for (name, a), (_, b) in zip(reference.named_buffers(), checkpointed.named_buffers()):
                torch.testing.assert_close(a, b, msg=name)

    def test_resume_restores_optimizer_scheduler_loss_history_rng_and_next_update(self):
        from scheduler import create_scheduler
        for opt_name in ('adamw', 'sgd'):
            config = load_config(ROOT / 'configs/final_adamw_cosine_temp.yaml')
            args = build_args(config)
            model = torch.nn.Linear(3, 2)
            model.criterion = torch.nn.Module()
            for name in ('s_I', 's_T', 'b_I', 'b_T'):
                setattr(model.criterion, name, torch.rand(5))
            model.criterion.temperature = .02
            model.temp = .02
            factory = lambda params: (torch.optim.SGD(params, lr=.01, momentum=.9, nesterov=True)
                                     if opt_name == 'sgd' else torch.optim.AdamW(params, lr=.0002))
            optimizer = factory(model.parameters())
            scheduler, _ = create_scheduler(args, optimizer)
            generator = torch.Generator().manual_seed(12)
            model(torch.ones(2, 3)).square().mean().backward(); optimizer.step(); scheduler.step(6)
            state = capture(model, optimizer, scheduler, None, generator, config, 'protocol', 1,
                            False, 3., 10., {'steps.jsonl': 123})
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'resume.pth'
                atomic_save(state, path)
                saved = torch.load(path, map_location='cpu')
            expected = (random.random(), np.random.rand(), torch.rand(2), torch.randperm(8, generator=generator))
            second = copy.deepcopy(model)
            for name in ('s_I', 's_T', 'b_I', 'b_T'):
                getattr(second.criterion, name).zero_()
            second_opt = factory(second.parameters())
            second_sched, _ = create_scheduler(args, second_opt)
            restore(saved, second, second_opt, second_sched, None, generator)
            self.assertEqual(random.random(), expected[0]); self.assertEqual(np.random.rand(), expected[1])
            torch.testing.assert_close(torch.rand(2), expected[2])
            torch.testing.assert_close(torch.randperm(8, generator=generator), expected[3])
            self.assertEqual(second_sched.state_dict(), scheduler.state_dict())
            for name in ('s_I', 's_T', 'b_I', 'b_T'):
                torch.testing.assert_close(getattr(second.criterion, name), getattr(model.criterion, name))
            for m, opt in ((model, optimizer), (second, second_opt)):
                opt.zero_grad(); m(torch.ones(2, 3)).square().mean().backward(); opt.step()
            for a, b in zip(model.parameters(), second.parameters()):
                torch.testing.assert_close(a, b)

    def test_full_configs(self):
        for name in ('final_adamw_cosine_temp.yaml', 'final_sgd_cosine_temp.yaml'):
            config = load_config(ROOT / 'configs' / name)
            args = build_args(config)
            self.assertEqual(config['mode'], 'assignment')
            self.assertTrue(all(value is None for value in config['subset'].values()))
            self.assertEqual((args.epochs, args.batch_size_train), (30, 128))
            self.assertEqual((args.sched, args.warmup_epochs, args.sogclr_gamma), ('cosine', 5, .8))
            self.assertFalse(config['evaluation']['simple_prompt'])
            self.assertFalse(config['runtime']['eval_amp'])
            self.assertTrue(config['checkpoint']['resumable'])
            self.assertEqual(config['temperature']['end'], .005)
