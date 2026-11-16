# First measured development baseline — November 16, 2026

Run: `20261116T220544Z_baseline_sogclr_adamw_dev_77494d`
Saved [plot](../reports/baseline_dev/overview.png) and
[summary](../reports/baseline_dev/summary.csv) are included for GitHub viewing.

Configuration: `configs/baseline_dev.yaml`. SogCLR + AdamW, seed 42,
1,024 training pairs, batch 128, one epoch (8 batches), 128 MSCOCO validation
images and 1,000 ImageNet images (one per class). Development uses a single
ImageNet prompt and no learning-rate warmup.

| Metric (%) | Initialization | After 1 development epoch |
|---|---:|---:|
| Image-to-text Recall@1 | 0.0000 | 2.3438 |
| Text-to-image Recall@1 | 0.3125 | 0.7813 |
| ImageNet zero-shot top-1 | 0.0000 | 0.3000 |
| Mean of the three | 0.1042 | 1.1417 |

First/last batch surrogate loss: 0.243381 / 0.122381. Epoch mean: 0.150433.
No AMP optimizer updates were skipped. Training took about 110 seconds;
the whole invocation, including validation/model setup/export, about 200 seconds.
Peak PyTorch allocated GPU memory: about 4,534 MiB.

The independent diagnostic run `20261116T220252Z_diagnostic_native_conv_64af2b`
reproduced all eight batch loss values exactly and the same final validation
metrics. That diagnostic omitted initialization evaluation.

Runtime findings:

- Ordinary batch-128 activation storage exceeded the 6 GB GPU.
- Encoder checkpointing allowed the batch to fit.
- The installed cuDNN stack produced non-finite FP16 convolution outputs.
  Native CUDA convolutions (`cudnn_enabled: false`) trained successfully.
- SogCLR estimator math now stays in FP32, and validation rejects non-finite
  similarities. Checkpointing may affect ResNet BatchNorm running statistics;
  keep runtime settings fixed in future comparisons.

At this measured speed, 781 full-data training batches would take roughly
three hours per epoch, excluding full validation, checkpointing, and other
overhead. This is a rough extrapolation, not a full-run benchmark.

These are pipeline/development measurements, not a full-data or 30-epoch baseline
and not a reliable estimate of final assignment performance. Different batches
contain different examples, so the loss decline alone does not establish
generalization or statistical significance. Keep the data and evaluation
protocol fixed for comparisons. One epoch cannot test SogCLR gamma behavior.

Plots: `results/20261116T220544Z_baseline_sogclr_adamw_dev_77494d/plots/overview.png`.
Checkpoint: `checkpoints/20261116T220544Z_baseline_sogclr_adamw_dev_77494d/best.pth`.
