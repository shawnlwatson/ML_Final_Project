# Initial cooling comparison

Requested budget: 2 epochs × 20 batches per epoch × 128 pairs per batch.
All runs revisit the same 2,560 CC3M training pairs in epoch 2. Seed 42,
AdamW (lr 0.0002, weight decay 0.02), no warmup, shared cosine learning-rate
schedule, identical encoders/initialization/data order and laptop runtime profile.
Validation remains the development subset protocol (128 COCO images, all 5
captions each, 1,000 ImageNet images, one per class, single prompt).

| Config | Global temperature |
|---|---|
| cooling_control.yaml | Fixed 0.01 |
| cooling_linear.yaml | Linear 0.01 → 0.005 |
| cooling_cosine.yaml | Half-cosine 0.01 → 0.005 |

Scheduling occurs before every batch, over all 40 training batches, without
restarting between epochs. Batch 1 uses 0.01; batch 40 uses 0.005.
The endpoint is an initial experimental choice, not a tuned optimum.

**Moving-average policy:** retain the inherited SogCLR moving-average estimator
and numerical shift updates. Epoch 1 (zero-indexed epoch 0) initializes sample
statistics; epoch 2 uses EMA with gamma 0.8. During cooling, historical statistics
come from earlier temperatures. They are an approximate, lagging estimator of a
changing objective, not an exact conversion to the current-temperature objective.
We do not reset the EMA each batch (that would remove the SogCLR history we want
to exercise). The fixed control uses the same policy and code path.

These experiments test that explicitly defined heuristic; they do not establish
the original fixed-temperature convergence guarantees for the scheduled method.
Future tests can investigate estimator lag or other history policies separately.
Compare validation metrics first: raw surrogate loss also changes when temperature
changes, so a lower plotted training loss alone is not evidence of improvement.
Single-seed short runs screen feasibility and early behavior, not final superiority.

Run: `python scripts/run_cooling_suite.py`. The suite executes sequentially to
avoid sharing the 6 GB GPU and exports combined plots and a CSV summary. Each
run also keeps epoch 1/2, best, and last model snapshots. Training snapshots do
not support exact optimizer/EMA-state resume; failed runs need a fresh start.

## Results — November 16, 2026

Suite: `results/cooling_suite_20261116T225108Z_731d31/`.
Selected figures and summaries are also saved in
[reports/initial_cooling/](../reports/initial_cooling/) for GitHub viewing.
All three runs completed in approximately **35 minutes**, including validation
and checkpoint export. Each completed 40 successful optimizer updates, with no
AMP skips. The suite verified identical data manifests, source snapshots,
initial validation metrics, and learning-rate histories. Recorded temperatures
were independently checked against every expected schedule value.

| Method | Epoch 1 mean score (%) | Epoch 2 image → text R@1 (%) | Epoch 2 text → image R@1 (%) | Epoch 2 ImageNet top-1 (%) | Epoch 2 mean score (%) |
|---|---:|---:|---:|---:|---:|
| Fixed 0.01 | 2.5813 | 6.2500 | 2.3438 | 0.7000 | **3.0979** |
| Linear 0.01 → 0.005 | 2.2500 | 5.4688 | 1.8750 | 0.6000 | 2.6479 |
| Cosine 0.01 → 0.005 | 2.0229 | 5.4688 | 2.1875 | 0.6000 | 2.7521 |

The best saved checkpoint for each method was epoch 2. Peak PyTorch allocated
GPU memory was approximately 4,534 MiB for every run. Each training epoch took
273–276 seconds; validation and setup account for the remaining elapsed time.

**Observation:** neither cooling schedule improved on fixed temperature in this
initial screen. Relative to the fixed control, final combined scores were lower
by 0.4500 percentage points for linear and 0.3458 points for cosine.

**Limits:** one seed, 2,560 training pairs, two epochs, small validation subsets,
single-prompt ImageNet evaluation, and the retained-EMA policy. These results do
not reject temperature scheduling generally or predict 30-epoch performance.
The final control advantage over cosine corresponds to just one extra correct
COCO image-to-text query, one extra correct text-to-image query, and one extra
ImageNet prediction. Avoid statistical-significance claims.

Possible follow-ups for discussion, not automatically launched: repeat seeds,
include a fixed-0.005 control to distinguish endpoint effects from scheduling,
or start warmer and cool to the original 0.01 rather than cooling below it.
The EMA-history interaction is another separate hypothesis to investigate.

Artifacts within the suite directory:

- `comparison/overview.png` and `.svg`: six-panel training/validation comparison.
- `comparison/temperature.png` and `.svg`: actual recorded temperature schedules.
- `comparison/summary.csv`: best-checkpoint metric summary.
- `suite.json`: run directories and completion status.
- `verification.json`: matched-input and schedule checks.
