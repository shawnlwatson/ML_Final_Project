# Saved experimental figures and summaries

These small, selected artifacts are committed so results remain visible on GitHub.
Raw run logs, full source/environment snapshots, data, and model weights remain
under the ignored `results/`, `data/`, and `checkpoints/` directories locally.

## Initial temperature-cooling comparison

[Training and validation plots](initial_cooling/overview.png) ·
[Temperature curves](initial_cooling/temperature.png) ·
[Metric summary](initial_cooling/summary.csv) ·
[Input and schedule verification](initial_cooling/verification.json)

![Initial temperature-cooling comparison](initial_cooling/overview.png)

All three runs use AdamW, seed 42, 2 epochs of 20 batches of 128, and the same
2,560 CC3M pairs. Validation uses 128 COCO images (640 captions), 1,000 ImageNet
images, and one ImageNet prompt. The fixed control holds temperature at 0.01;
linear and cosine schedules cool to 0.005. SogCLR retains its moving averages
while temperature changes; this is an approximate estimator of a changing target.

| Method | Final image → text R@1 (%) | Final text → image R@1 (%) | Final ImageNet top-1 (%) | Final mean (%) |
|---|---:|---:|---:|---:|
| Fixed 0.01 | 6.2500 | 2.3438 | 0.7000 | **3.0979** |
| Linear cooling | 5.4688 | 1.8750 | 0.6000 | 2.6479 |
| Cosine cooling | 5.4688 | 2.1875 | 0.6000 | 2.7521 |

These single-seed development measurements do not establish statistical
significance or full-protocol performance. See the
[experiment notes](../notes/cooling_experiments.md) for scope and limitations.

## Original pipeline check

[Baseline development plots](baseline_dev/overview.png) ·
[Summary](baseline_dev/summary.csv) · [Notes](../notes/baseline.md)

This earlier check used one epoch over 1,024 training pairs. It has a different
training budget and should not be treated as the matched control above.
