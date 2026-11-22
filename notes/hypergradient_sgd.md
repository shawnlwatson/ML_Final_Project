# Adaptive learning rate with Nesterov SGD

## November 20 retry

The original adaptive run failed with CUDA OOM after 15 batches, before any
post-training validation. The original constant-LR 0.03 control completed
but ended near chance. Preserve those results as a failed comparison.

The authorized retry compares constant LR 0.01 with adaptive LR starting
at 0.01, beta 1e-7, bounds [0.001, 0.05]. Both retain fixed temperature
0.01, seed/data seed 42, Nesterov momentum 0.9, weight decay 0.02,
51,200 pairs, batch 128, and two epochs of 400 batches. Adaptive runs first.
The previous-direction history is now stored in CPU RAM and transferred
per parameter during the hypergradient computation. This preserves the
update formula while reducing persistent GPU memory, with transfer overhead.
Both children inherit PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 to limit
allocator fragmentation. These measures reduce memory pressure but do not
guarantee every batch fits. Unit tests passed (43); CUDA beta-zero parity
with PyTorch SGD passed for 20 updates, including CPU history verification;
the AMP overflow check preserved adaptive state.

```bash
PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 .venv/bin/python scripts/run_cooling_suite.py --name hyper_sgd_bounded_400 --vary-optimizer --configs hyper_sgd_bounded_lr0_0p01_400.yaml sgd_constant_lr_0p01_400.yaml
```

## Original comparison protocol

Compare fixed LR 0.03 against bounded additive online hypergradient descent,
starting at LR 0.03. Both use SogCLR, fixed temperature 0.01, momentum 0.9
with Nesterov, weight decay 0.02, seed/data seed 42, batch size 128,
51,200 training pairs, and two epochs of 400 batches. Validation uses
1,000 COCO images and 5,000 ImageNet images, matching the prior large runs.
Neither run uses an external learning-rate schedule or warmup. A fresh
constant-LR control is needed: previous SGD runs used cosine LR decay.

The adaptive optimizer implements the one-step hypergradient method from
https://github.com/gbaydin/hypergradient-descent with PyTorch's Nesterov
momentum convention. Each successful step adds beta times the dot product
of the current regularized gradient and the preceding update direction to
the learning rate. Beta is 1e-6, and LR is bounded to [1e-5, 0.1]. Positive
alignment increases LR; negative alignment decreases it. This is a local
hypergradient approximation, not differentiation through the full training
trajectory or SogCLR moving-average state. Raw dot products depend on
gradient scale, so beta and bound hits must be inspected when interpreting
the result. AMP-skipped updates do not change optimizer history or LR.

Step logs include the actual LR, hypergradient, bound hits, and successful
update count. The optimizer needs one additional direction tensor per
parameter. Runner checkpoints remain model-only, not resumable optimizer
checkpoints, despite the optimizer supporting its own state_dict.

Run the matched comparison:

```bash
.venv/bin/python scripts/run_cooling_suite.py --name hyper_sgd_400 --vary-optimizer --configs sgd_constant_lr_0p03_400.yaml hyper_sgd_fixed_0p01_400.yaml
```

This experiment isolates adaptive learning rate; temperature remains fixed.
It does not establish whether temperature cooling and adaptive LR combine well.
