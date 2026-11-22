# Longer SGD learning-rate calibration

Selected initial learning rates: **0.003, 0.01, 0.03**.
All runs use fixed temperature 0.01, Nesterov momentum 0.9, weight decay 0.02,
seed 42 for training and selection, and the same 12,800 CC3M image–text pairs.
Budget: **2 epochs × 100 batches × 128**, or 200 attempted updates per run.
Each epoch revisits the same selected examples in a fresh seeded shuffle.

The learning-rate schedule remains two-epoch cosine decay with no warmup and
minimum LR 1e-6. The initial rates correspond to epoch-2 rates of 0.0015005,
0.0050005, and 0.0150005. Temperature does not cool during this calibration.
All other settings are shared; momentum tuning and temperature comparisons are
separate follow-ups.

Validation uses the larger fixed subset protocol: 1,000 COCO images (5,001
captions), 5,000 ImageNet images, single ImageNet prompt. Selection stays at seed
42, preserving validation examples from the earlier larger experiments. Training
size and schedule horizon differ from both the 40-update and 800-update runs,
so compare rates primarily within this new sweep. The short screen's 128-image
COCO candidate pool is different and its scores are not directly comparable.

## Saved-checkpoint diagnostic

Before launch, inspect the short checkpoints using `scripts/check_embeddings.py`:
64 fixed held-out COCO images, each paired with its first caption, identical for
all checkpoints. Report normalized image/text feature spread, pairwise cosine
similarity, unique retrieval winners, and FP16-versus-FP32 normalization effects.
Compare ordinary saved BatchNorm running statistics with an in-memory batch-stat
diagnostic (dropout stays disabled). The latter is exploratory, not a replacement
validation protocol. No saved checkpoint is modified or recalibrated.

The previous short sweep ended near chance at every LR. A decreasing training
surrogate loss alone does not distinguish slow learning, representation collapse,
or inference-statistics issues. Interpret the saved-checkpoint diagnostic before
committing to the longer sweep; record any concern rather than silently changing
the training or validation method.

## Execution

```bash
python -u scripts/run_cooling_suite.py --name sgd_lr_medium --vary-learning-rate \
  --configs sgd_lr_0p003_medium.yaml sgd_lr_0p01_medium.yaml sgd_lr_0p03_medium.yaml
```

Append `--preflight` for checks only. Runs execute sequentially. Expected duration
is 50–60 minutes/run, approximately 2.5–3 hours total including validation/export.
AMP skips are reported as warnings with actual successful-update counts. The
detached process requires the laptop awake and WSL running. No other optimizer,
momentum, or temperature trials are automatically launched.

## Diagnostic findings and launch

Diagnostic artifacts: `results/sgd_embedding_check_20261119T173216Z/diagnostics.json`.
All sampled features were finite and nonzero. FP32 normalization did not change
the measured feature spread. For the short 0.01 and 0.03 runs, mean pairwise text
cosine similarities were approximately 0.9986 and 0.9997, and all 64 diagnostic
captions retrieved the same top image. The longer saved SGD-0.01 checkpoint had
mean text similarity about 0.8638 and 33 distinct top-image choices. The short
0.001/0.003 checkpoints also had highly similar text embeddings (0.9763/0.9924).

Using batch statistics for the image encoder in memory did not resolve the low
text variation or single-image preference of the higher-LR short checkpoints.
This is consistent with poor early discriminability, not evidence of a simple
normalization overflow. It does not alone establish training-induced collapse:
only 64 examples were inspected and the longer reference used different training
data and budget. No checkpoint or evaluation method was changed. The longer
calibration proceeds to test whether useful validation progress emerges.

Launched November 19, 2026, at approximately 11:34 a.m. America/Chicago, after
all three preflight checks and 36 tests passed. Startup confirmed the correct
12,800-pair/100-batch data configuration and active GTX 1660 Ti use.

- Suite: `results/sgd_lr_medium_20261119T173403Z_aa64ba/suite.json`.
- Console log: `results/launches/sgd_lr_medium_20261119T173400Z.log`.
- Process record: `results/launches/latest_sgd_lr_medium.json`.
- First run: `results/20261119T173406Z_sgd_fixed_0p01_lr_0p003_medium_d0e4f2`.

This records startup, not completed sweep results. All three runs are new;
the checkpoint diagnostic is separate and no longer occupies the GPU.
