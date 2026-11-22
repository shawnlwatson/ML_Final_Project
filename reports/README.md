# Saved experimental figures and summaries

## Consolidated report views

The current report entry points are organized by optimizer and decision:

| Optimizer | Promising candidates and controls | Discarded trials and superseded screens |
|---|---|---|
| AdamW | [Comparison](adamw/promising/README.md) | [Comparison](adamw/discarded/README.md) |
| SGD | [Comparison](sgd/promising/README.md) | [Comparison](sgd/discarded/README.md) |

Each contains a comparison chart and final/best-epoch CSV metrics. Budgets and
validation protocols are plotted separately. Failed jobs are not scored from
their initial validation. Local raw evidence is in `results/archive/`; weights
remain in `checkpoints/`. No raw files or weights were deleted.

The sections below are historical snapshots of earlier comparisons.

These small, selected artifacts are committed so results remain visible on GitHub.
Raw run logs, full source/environment snapshots, data, and model weights remain
under the ignored `results/`, `data/`, and `checkpoints/` directories locally.

## Larger baseline-versus-cosine comparison

[Training and validation plots](cosine_400/overview.png) ·
[Temperature curves](cosine_400/temperature.png) ·
[Metric summary](cosine_400/summary.csv) ·
[Verification](cosine_400/verification.json) ·
[Experiment notes](../notes/cosine_400_plan.md)

![Larger cosine cooling comparison](cosine_400/overview.png)

Both runs use AdamW, seed 42, 2 epochs of 400 batches of 128 over the same
51,200 CC3M pairs. Validation uses 1,000 COCO images (5,001 captions) and 5,000
ImageNet images with a single prompt. The temperature history policy and all
other training settings are matched.

| Method | Final image → text R@1 (%) | Final text → image R@1 (%) | Final ImageNet top-1 (%) | Final mean (%) |
|---|---:|---:|---:|---:|
| Fixed 0.01 | 23.1000 | 16.2168 | 13.5200 | 17.6123 |
| Cosine 0.01 → 0.005 | 25.9000 | 16.1568 | 13.5000 | **18.5189** |

Cosine improved the combined score by 0.9067 percentage points, primarily through
image-to-text retrieval. This is promising single-seed evidence; replication is
needed before claiming a consistent advantage. Different validation candidate
pools make these scores unsuitable for direct comparison with the smaller
screen below or the professor's full-protocol benchmarks. Per-epoch measurements
are saved in `control_validation.jsonl` and `cosine_validation.jsonl`.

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
