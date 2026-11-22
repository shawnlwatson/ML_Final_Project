# Full assignment runs: prepared, not launched

Prepared November 22. The user requested a hold before execution. Neither full
training run has started. Short synthetic verification updates are not assignment
training, do not use the real training images, and do not produce candidate models.

| Setting | AdamW | SGD |
|---|---|---|
| Config | `configs/final_adamw_cosine_temp.yaml` | `configs/final_sgd_cosine_temp.yaml` |
| Initial/peak LR | 0.0002 | 0.01 |
| LR scheduler | Professor's epoch cosine, floor 0.000001 | Same |
| Warmup | Professor's implementation, parameter 5 | Same |
| Temperature | Batch cosine 0.03 → 0.005 | Same |
| Loss | SogCLR, gamma 0.8 | Same |
| Weight decay | 0.02, original no-decay exclusions | Same |
| Momentum | AdamW defaults | Nesterov 0.9 |
| Data / duration | 100,000 pairs; batch 128; 30 epochs | Same |

The notebook clones the `project` branch, audited at commit
`4466249720ea6be09cd42b2f8aec1111fb504145`. It launches SogCLR with AMP,
pretrained ResNet-50/DistilBERT, gamma 0.8, epochs 30, and the default cosine
scheduler. Architecture, augmentations, caption preprocessing, prompt classes,
and cosine scheduler sources are byte-identical to that branch. The SogCLR
forward formula matches its AST after removing the documented FP32 precision
guards. Resolved args/configs and reference commands are in
[methods_check.json](methods_check.json).

## Dataset and evaluation

- All 100,000 training image/text annotations are selected, with shuffled epochs.
- Professor's `drop_last=True` is preserved: **781 batches × 128 = 99,968 pairs
  per epoch**. The shuffled final 32 pairs are dropped each epoch. Total attempted
  updates are **23,430** per model. This is not a 400-batch subset.
- Retrieval uses all **5,000 COCO images and 25,009 captions** with original
  mappings; both directions report Recall@1, plus Recall@5/10.
- Zero-shot evaluation uses all **50,000 ImageNet validation images**, 1,000
  classes, original normalization and center crop, and all **80 prompt templates**.
- Every epoch is evaluated in FP32; score is mean of the two Recall@1 values
  and ImageNet top-1. Best model selection uses that full validation score.
- Hidden test sets are not released. These jobs cannot report hidden-test
  results; the professor evaluates the submitted models on those sets.
- [data_check.json](data_check.json) records successful decoding of all
  **155,000 images**, annotation/manifest fingerprints, and no failures.

## Exact schedule behavior

We preserve the supplied scheduler and call timing, not an invented replacement.
The professor's parameter `warmup_epochs=5` actually drives ticks after first-epoch
batches 1, 101, 201, 301, 401, and 501; it is not five full warmup epochs. At
epoch boundaries the original code calls `scheduler.step(epoch + 5 + 1)`.
This reaches the LR floor for the final five training epochs. See the actual
[epoch LR plan](epoch_lr_plan.csv). Two-epoch development runs disabled warmup;
their LR trajectories are not identical to these full schedules.

Temperature spans all 23,430 attempted batches without an epoch reset, reaching
0.005 on the final batch. SogCLR moving-average history is retained; cooling
therefore remains an approximate estimator with changing temperature.

## Hardware safeguards and evidence

Native CUDA convolution avoids the previously observed cuDNN/FP16 NaNs on this
driver. Activation checkpointing retains a true contrastive batch of 128. For
these final runs, residual-block replay restores BatchNorm running buffers so
recomputation does not update them twice. A ResNet-50 regression test verifies
matching outputs, gradients, and running statistics against ordinary training.
This corrects a numerical implementation difference present in earlier screens.

SogCLR loss calculations use FP32 inside AMP to preserve the small epsilon and
moving-average numerics. Evaluation uses FP32, like the professor's evaluation
path; batches are reduced to 32 for memory without subsampling validation data.

[gpu_check.json](gpu_check.json) records two synthetic batch-128 updates for
each optimizer, plus allocations matching all three full-size retrieval score
buffers concurrently with FP32 ResNet and 80-prompt text inference. Training
peaked at approximately 4,485 MiB for AdamW and 4,137 MiB for SGD. This is a
memory/finite-output check, not a complete end-to-end validation pass or a
guarantee that every future batch fits if other applications consume GPU memory.

## Checkpoints and recovery

Each epoch saves a full-state checkpoint before validation, then another after
validation and scheduler advancement. It includes model, optimizer, scheduler,
AMP scaler, SogCLR `s_I/s_T/b_I/b_T`, temperature, Python/NumPy/Torch/CUDA RNG,
and loader-generator state. Files are atomically replaced after a disk flush.
Model-only `epoch_NNN.pth`, `last.pth`, and `best.pth` remain loadable with the
professor's `checkpoint['model']` evaluation code.

Recovery resumes at an **epoch boundary**, not in the middle of a batch/epoch.
An interrupted epoch is rerun from the last boundary. A validation failure can
resume validation without rerunning the completed epoch. Metric logs roll back
to checkpoint offsets to avoid duplicate batches. Configuration, data protocol,
training source, and installed package changes are rejected on resume.

CPU regression checks verify optimizer/scheduler/history/RNG round trips and
identical next updates. [resume_gpu_check.json](resume_gpu_check.json) records
tiny synthetic CUDA/AMP continuation checks for both optimizers.

## Commands for the eventual launch

Preflight only (safe while launch is on hold):

```bash
.venv/bin/python scripts/run_final_models.py --preflight
```

When the user explicitly releases the hold, run sequentially with allocator
fragmentation mitigation and cached pretrained models:

```bash
PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -u scripts/run_final_models.py
```

The suite writes full-run metrics and comparison plots under
`results/full_assignment_<timestamp>_<id>/`. Recover an interrupted suite with
the same environment and `--resume-suite results/full_assignment_<timestamp>_<id>`.
For one run, use `scripts/experiment.py <original-config> --resume <run-directory>`.
No full jobs should be launched until the user's pending step is complete.
