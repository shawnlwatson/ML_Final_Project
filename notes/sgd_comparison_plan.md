# SogCLR temperature comparison using SGD

Two new matched runs on the larger local development protocol:

| Configuration | Plot label | Temperature |
|---|---|---|
| sgd_fixed_0p01.yaml | sgd_fixed_0.01 | Fixed 0.01 |
| sgd_cosine_0p03_0p005.yaml | sgd_cosine_0.03_0.005 | Cosine 0.03 → 0.005 |

Both use SogCLR, training seed 42, data-selection seed 42, 51,200 fixed CC3M
pairs, 2 epochs of 400 batches at batch size 128 (800 updates). Validation uses
the same 1,000 COCO images and 5,000 ImageNet images as the previous larger
AdamW screen, with a single ImageNet prompt. All examples remain matched.

Optimizer: **torch.optim.SGD with Nesterov momentum 0.9**, initial learning rate
**0.01**, and weight decay **0.02**. The repository's `opt: sgd` factory selects
Nesterov SGD, rather than momentum-free SGD. Bias/normalization parameters keep
the inherited no-weight-decay treatment. The same cosine learning-rate schedule,
no warmup, AMP, activation checkpointing, and native CUDA convolution settings
apply to both runs. Temperature cools across all 800 batches without restarting.

## Interpretation

This first SGD learning rate is an experimental choice, not a tuned optimum.
It differs from AdamW's 0.0002, so comparison against the previous AdamW runs
also involves optimizer-specific learning-rate settings. Furthermore, SGD uses
coupled L2 regularization whereas AdamW decouples weight decay; equal numeric
weight decay does not imply equal effective regularization. These runs test
whether cooling helps within this shared SGD setting. They do not by themselves
establish which optimizer is best after fair hyperparameter tuning.

Both SGD controls must be trained: the saved AdamW baseline cannot substitute
for a fixed-temperature SGD baseline. No old run is retrained or modified.
Inspect final/best validation metrics, all three components, losses, and skipped
updates. A poor result may require SGD learning-rate/regularization tuning rather
than rejection of SGD or the temperature hypothesis. Results remain single-seed
development measurements, not the full assignment protocol.

```bash
python -u scripts/run_cooling_suite.py --name sgd_temperature_comparison \
  --configs sgd_fixed_0p01.yaml sgd_cosine_0p03_0p005.yaml
```

Append `--preflight` for checks only. The pair runs sequentially on the GPU;
estimated total duration is about six hours of training plus validation/export.
The detached job requires the laptop awake and WSL running. It does not configure
or consume a Colab GPU.

## Launch record

Started November 18, 2026, at approximately 6:26 p.m. America/Chicago.
All 32 tests and both data/config checks passed. Startup confirmed the expected
SGD arguments, the same selected data as the earlier larger seed-42 baseline,
and active GTX 1660 Ti use. This records startup, not completed results.

- Suite: `results/sgd_temperature_comparison_20261119T002606Z_31c663/suite.json`.
- Console log: `results/launches/sgd_temperature_20261119T002603Z.log`.
- Process record: `results/launches/latest_sgd_temperature.json`.
- First run: `results/20261119T002609Z_sgd_fixed_0p01_055f35`.

The fixed-temperature SGD control runs first, followed automatically by the
SGD cosine run. No AdamW or Colab run is started by this suite.
