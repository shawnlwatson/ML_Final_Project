"""Small CPU checks for experiment provenance and evaluation correctness."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'bimodal_exps'))
from experiment import load_config, override, select_indices, imagenet_indices, digest


class ExperimentTests(unittest.TestCase):
    def test_inheritance_and_override_leave_reference_unchanged(self):
        reference = load_config(ROOT / 'configs/baseline.yaml')
        dev = load_config(ROOT / 'configs/baseline_dev.yaml')
        self.assertEqual(dev['training']['epochs'], 1)
        self.assertEqual(dev['training']['batch_size_train'], 128)
        override(dev, 'training.lr=0.001')
        self.assertEqual(reference['training']['lr'], 0.0002)
        self.assertEqual(dev['training']['lr'], 0.001)
        with self.assertRaises(ValueError):
            override(dev, 'training.typo=2')

    def test_subset_is_repeatable_without_global_random_state(self):
        import random
        first = select_indices(100000, 1024, 42)
        random.seed(100)
        self.assertEqual(first, select_indices(100000, 1024, 42))
        self.assertNotEqual(first, select_indices(100000, 1024, 43))
        self.assertEqual(len(set(first)), 1024)
        self.assertNotEqual(first, list(range(1024)))
        for count in (0, 100001, -1, 1.5, True):
            with self.assertRaises(ValueError):
                select_indices(100000, count, 42)

    def test_imagenet_subset_preserves_original_labels(self):
        samples = [(f'{label}/{i}.jpg', label) for label in range(1000) for i in range(2)]
        chosen = imagenet_indices(samples, list(range(1000)), 1000, 42)
        self.assertEqual({samples[i][1] for i in chosen}, set(range(1000)))
        self.assertEqual(chosen, imagenet_indices(samples, list(range(1000)), 1000, 42))

    def test_cyclic_inheritance_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'cycle.yaml'
            path.write_text('extends: cycle.yaml\n')
            with self.assertRaises(ValueError):
                load_config(path)

    def test_retrieval_subset_rebuilds_caption_mapping(self):
        from dataset.caption_dataset import re_eval_dataset
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'captions.json'
            path.write_text(json.dumps([
                {'image': 'b.jpg', 'caption': ['b1', 'b2']},
                {'image': 'a.jpg', 'caption': ['a1']},
            ]))
            dataset = re_eval_dataset(str(path), None, directory)
            self.assertEqual(dataset.img2txt, {0: [0, 1], 1: [2]})
            self.assertEqual(dataset.txt2img, {0: 0, 1: 0, 2: 1})

    def test_retrieval_metric_directions(self):
        import numpy as np
        from clip import itm_eval
        # Both images retrieve a correct text; only 2 of the 3 texts retrieve their image.
        scores = np.array([[3., 2., 1.], [0., 4., 5.]])
        result = itm_eval(scores, scores.T, {0: 0, 1: 0, 2: 1}, {0: [0, 1], 1: [2]})
        self.assertEqual(result['txt_r1'], 100.)  # image-to-text
        self.assertAlmostEqual(result['img_r1'], 200 / 3)  # text-to-image
        scores[0, 0] = np.nan
        with self.assertRaises(FloatingPointError):
            itm_eval(scores, scores.T, {0: 0, 1: 0, 2: 1}, {0: [0, 1], 1: [2]})

    def test_sogclr_half_precision_underflow_has_finite_loss_and_gradients(self):
        import torch
        from unittest.mock import patch
        from models.losses import SogCLR_Loss
        # Run a tiny estimator on CPU despite the inherited CUDA-only constructor.
        with patch.object(torch.Tensor, 'cuda', lambda tensor: tensor):
            loss_fn = SogCLR_Loss(N=4, world_size=1, bsz=4, temperature=0.01)
        images = torch.eye(4, dtype=torch.float16, requires_grad=True)
        texts = torch.eye(4, dtype=torch.float16, requires_grad=True)
        ids = torch.arange(4)
        loss, _, _ = loss_fn(images, texts, ids, ids, 0)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(images.grad).all())
        self.assertTrue(torch.isfinite(texts.grad).all())

    def test_assignment_mode_rejects_smaller_batch(self):
        from experiment import prepare
        config = load_config(ROOT / 'configs/baseline.yaml')
        config['training']['batch_size_train'] = 32
        with self.assertRaisesRegex(ValueError, 'Assignment mode requires'):
            prepare(config)

    def test_protocol_hash_independent_of_mapping_order(self):
        self.assertEqual(digest({'a': 1, 'b': 2}), digest({'b': 2, 'a': 1}))

    def test_plot_selects_best_score_and_rejects_different_protocols(self):
        from plot_results import plot
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = load_config(ROOT / 'configs/baseline_dev.yaml')
            import yaml
            for name, protocol in [('first', 'same'), ('second', 'different')]:
                folder = root / name
                folder.mkdir()
                (folder / 'metadata.json').write_text(json.dumps(
                    {'protocol_sha256': protocol, 'status': 'completed'}))
                (folder / 'config.yaml').write_text(yaml.safe_dump(config))
                vals = [{'epoch': epoch, 'image_to_text_r1': score,
                         'text_to_image_r1': score, 'imagenet_top1': score,
                         'assignment_score': score} for epoch, score in [(0, 1), (1, 3), (2, 2)]]
                (folder / 'validation.jsonl').write_text('\n'.join(json.dumps(v) for v in vals))
            plot([root / 'first'], root / 'plots')
            summary = json.loads((root / 'plots/summary.json').read_text())
            self.assertEqual(summary[0]['best_epoch'], 1)
            self.assertTrue((root / 'plots/overview.png').is_file())
            with self.assertRaises(ValueError):
                plot([root / 'first', root / 'second'], root / 'bad')

    def test_plot_labels_use_actual_temperatures_without_budget_or_hash(self):
        from plot_results import experiment_label
        config = {'name': 'cooling_cosine_wide_2e400b',
                  'training': {'ita_type': 'sogclr', 'temp': 0.015},
                  'temperature': {'schedule': 'cosine', 'start': 0.015, 'end': 0.0025}}
        self.assertEqual(experiment_label(config), 'cosine_0.015_0.0025')
        self.assertEqual(experiment_label({'name': 'old_name_2e400b',
                                         'training': {'ita_type': 'sogclr', 'temp': 0.01}}), 'fixed_0.01')


if __name__ == '__main__':
    unittest.main()
