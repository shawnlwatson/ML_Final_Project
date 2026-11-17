# Repeatable experiments

Run commands from this repository in a WSL terminal. VS Code should use
`${workspaceFolder}/.venv/bin/python`.

```bash
source .venv/bin/activate
python scripts/experiment.py configs/baseline_dev.yaml --dry-run
python scripts/experiment.py configs/baseline_dev.yaml
```

For a fresh Python 3.10 environment, install both dependency files:

```bash
python -m pip install -r requirements.txt -r requirements-experiments.txt
```

The dry run validates configuration, annotation files, selected image paths, and
ImageNet class structure without loading pretrained models or using the GPU.
The first real run downloads the assignment's pretrained encoders.

## Configurations

The professor's Colab reports the full-protocol comparison targets: CLIP average
14.22% and SogCLR average 16.55%. See [references/README.md](references/README.md)
for component metrics and the saved notebook. These are externally reported
benchmarks; our local development measurements remain separate.

`configs/baseline.yaml` is the reference SogCLR + AdamW configuration: full
100,000-pair training data, batch 128, 30 epochs, pretrained ResNet-50 and
DistilBERT, and full validation sets with the original ImageNet prompt ensemble.
It is a configuration, not a claim that a full baseline has been measured.

`configs/baseline_dev.yaml` inherits that configuration and uses:

- One epoch on 1,024 fixed, randomly selected CC3M training pairs (8 batches).
- 128 fixed MSCOCO validation images, with all five captions per image.
- 1,000 fixed ImageNet validation images, one per original class.
- A single `a photo of a {class}.` prompt for faster development evaluation.
- No warmup, so a one-epoch diagnostic does useful training. This is a short
  schedule, not a reproduction of the first epoch of the 30-epoch schedule.
- The laptop runtime profile: encoder activation checkpointing and native CUDA
  convolutions (`cudnn_enabled: false`) at batch 128.

`configs/baseline_laptop.yaml` keeps the full assignment protocol and applies
those same runtime settings. Use it for full runs on this laptop. The reference
`baseline.yaml` retains ordinary cuDNN execution for other hardware.

Development results use smaller retrieval candidate pools and a different prompt
protocol. They are useful for debugging and screening, not assignment scores.
Training and validation data remain separate. The initialization evaluation
(epoch 0) includes random projection heads, so pretrained encoders alone do not
imply an already aligned image/text model.

Create a new YAML file with `extends: baseline_dev.yaml`, choose a distinct
`name`, and override settings. Alternatively, make a recorded one-off override:

```bash
python scripts/experiment.py configs/baseline_dev.yaml \
  --set name=dev_lr_1e4 --set training.lr=0.0001
```

Both loss (`training.ita_type`) and optimizer (`training.opt`) use the original
training script's names. Other methods in the inherited repository have not all
been validated; an exposed option is not a guarantee that its implementation
works. `momentum` is available for SGD experiments.

To use the full training dataset for one diagnostic epoch:

```bash
python scripts/experiment.py configs/baseline_dev.yaml \
  --set name=baseline_full_data_one_epoch --set subset.train=null
```

Assignment mode rejects changes to required encoders, pretrained initialization,
batch size, epoch count, full-data selection, and the full prompt protocol.
Development mode permits changes but keeps them recorded and labeled.

## Outputs

Every invocation creates unique, matching directories:

```text
results/<UTC timestamp>_<name>_<unique suffix>/
  config.yaml            Resolved configuration, including overrides
  args.json              Resolved training-script arguments
  metadata.json          Status, Git commit, protocol, timing, checkpoint location
  environment.json       PyTorch/CUDA/cuDNN versions and GPU details
  data_manifest.json     Exact selected indices/files, annotation hashes, counts
  source.zip             Snapshot of training code, scripts, and configurations
  source.patch           Tracked code differences from the saved Git commit
  packages.txt           Installed package versions
  console.log            Training and evaluation output
  steps.jsonl            Per-batch loss, learning rate, GPU memory, AMP update status
  epochs.jsonl           Epoch training averages and duration
  validation.jsonl       Epoch-0 and later validation measurements
  plots/
    overview.png         Training and validation plots
    overview.svg         Scalable version
    summary.csv          Best validation measurement and run details
    summary.json
checkpoints/<same run ID>/
  last.pth               Latest completed training epoch
  best.pth               Best post-training validation score
```

`checkpoint.keep_every_epoch: true` retains each epoch in addition to best/last.
Weights use the original `{'model': state_dict}` format with extra metadata;
the original evaluation script can load them. These are model snapshots, not
exact training-resume checkpoints: optimizer, RNG, and SogCLR moving-average
state are not restored. Rerunning a configuration starts a fresh experiment.

Subset selection is seeded independently of training randomness. ImageNet
subsets preserve original class indices, and MSCOCO caption mappings are rebuilt
after selection. Training shuffles and worker RNGs are seeded. CUDA deterministic
operations are requested with warnings for unsupported operations; bit-for-bit
reproducibility across different hardware/software is not promised. Annotation
contents are hashed, while raw image contents are not; keep the supplied datasets
unchanged between runs. Any dropped incomplete training batch is reflected in
the manifest's actual examples-per-epoch count.

## Evaluation and plots

### Initial cooling experiment suite

The matched 2-epoch × 20-batch × 128 comparison has three configurations:
`cooling_control.yaml`, `cooling_linear.yaml`, and `cooling_cosine.yaml`.
Each uses 2,560 training pairs, revisited in epoch 2, and AdamW. The control
holds temperature at 0.01; linear and half-cosine schedules cool from 0.01 to
0.005 over all 40 batches. Temperature does not restart at the epoch boundary.

```bash
python scripts/run_cooling_suite.py
```

The suite runs sequentially and saves a combined comparison under a unique
`results/cooling_suite_*/comparison/` directory, including `temperature.png`.
Each individual run still gets all normal logs, configuration, and checkpoints.
To run only one configuration:

```bash
python scripts/experiment.py configs/cooling_linear.yaml
```

See [notes/cooling_experiments.md](notes/cooling_experiments.md) for the explicit
moving-average history policy, first measured results, and interpretation limits.
Changing temperature changes the estimator's target; retained historical
statistics are an approximation, not an exact temperature conversion.

### Metrics and saved-checkpoint evaluation

The larger baseline-versus-cosine screen uses 51,200 training pairs, 2 epochs
of 400 batches at batch size 128, and larger validation subsets (1,000 COCO
images and 5,000 ImageNet images). To validate its setup or launch it:

```bash
python scripts/run_cooling_suite.py --name cosine_screen_2e400b \
  --configs cooling_control_400.yaml cooling_cosine_400.yaml --preflight
python -u scripts/run_cooling_suite.py --name cosine_screen_2e400b \
  --configs cooling_control_400.yaml cooling_cosine_400.yaml
```

See [the larger-screen plan](notes/cosine_400_plan.md) for budget, evaluation
differences, and decision criteria. The suite derives expected update counts
from the run configuration and manifest, so both 40- and 800-update suites use
the same verification and plotting tools.

The runner evaluates before training and after every configured number of epochs,
including the final epoch. Metrics are percentages:

`score = (image_to_text_r1 + text_to_image_r1 + imagenet_top1) / 3`

This differs from the inherited code's `r_mean`, which also averages Recall@5
and Recall@10. Best post-training model selection uses the assignment's three
metrics. Epoch 0 remains in plots but cannot become the saved best trained model.

Evaluate a trusted local checkpoint with an explicit data/evaluation configuration:

```bash
python scripts/evaluate.py configs/baseline_dev.yaml checkpoints/RUN_ID/best.pth
```

Regenerate plots or compare runs without training again:

```bash
python scripts/plot_results.py results/RUN_ID --output results/baseline_plots
python scripts/plot_results.py results/RUN_A results/RUN_B --output results/comparison
```

Comparisons reject different subset/evaluation protocols, training budgets, and
checkpointing/cuDNN settings. Compare validation metrics across losses; raw loss scales
need not be comparable. Failed/interrupted runs keep their status and logs; never
treat an initialization-only plot as a completed trained baseline.

## Laptop memory

The baseline keeps batch size 128. An out-of-memory error is recorded as a failed
run; the runner never silently reduces batch size or resolution. The optional
`runtime.gradient_checkpointing` enables the installed encoders' checkpointing,
trading extra computation for activation memory. ResNet BatchNorm running
statistics can also be affected by recomputation; record this setting and use it
consistently when comparing runs. Changing to smaller contrastive batches or
ordinary gradient accumulation is not equivalent to batch 128.

The unmodified activation-storage path was tested at batch 128 on this laptop
and exhausted the 6 GB GPU. The full reference configuration therefore needs
checkpointing or a larger GPU before a full run is attempted.

The installed GPU/driver/cuDNN combination also produced non-finite values in a
ResNet FP16 convolution. Native CUDA convolutions produced finite training steps;
the laptop profile disables cuDNN. A future Windows NVIDIA driver update may
allow re-enabling it after testing, but keep that change separate from algorithm
comparisons. GPU computation and AMP remain enabled with cuDNN disabled.

Retrieval score buffers now match the similarity tensor's dtype under AMP, and
SogCLR's exponential estimator is computed in FP32 to prevent its epsilon from
rounding to zero under FP16. Validation rejects non-finite similarities. These
numerical guards are included in the baseline code snapshot rather than treated
as algorithmic improvements.

Data, caches, results, and checkpoints are excluded from Git. Configurations,
scripts, notes, and documentation are versioned. No outputs are uploaded
automatically.

## Verification

```bash
python -m unittest discover -s tests -v
python scripts/experiment.py configs/baseline.yaml --dry-run
```
