# Four-range short cosine screen

All four configurations use seed 42, the same fixed 2,560 CC3M image–text pairs,
AdamW (initial lr 0.0002, weight decay 0.02), and 2 epochs of 20 batches at batch
size 128. Each run has 40 updates and revisits the same training pairs in epoch
2. Initialization, augmentations, batch order, learning-rate schedule, and laptop
runtime profile are matched. Checkpoints are saved after each epoch.

Validation: 128 COCO images with all their captions, 1,000 ImageNet images (one
per class), and the single-prompt development protocol. Evaluation occurs at
initialization and after epochs 1 and 2.

| ID / config | Cosine endpoints | Mean scheduled temperature |
|---|---|---:|
| A: cosine_range_a_short.yaml | 0.015 → 0.0025 | 0.00875 |
| B: cosine_range_b_short.yaml | 0.020 → 0.0020 | 0.01100 |
| C: cosine_range_c_short.yaml | 0.025 → 0.0010 | 0.01300 |
| D: cosine_range_d_short.yaml | 0.030 → 0.0005 | 0.01525 |

A is the reference for this sweep, not a fixed-temperature baseline. It must be
trained again under the short budget: the earlier 51,200-pair/800-update wide
cosine measurement cannot substitute for a 2,560-pair/40-update control.

Each half-cosine schedule starts on batch 1 and reaches its endpoint on batch
40, without restarting at the second epoch. The inherited retained-EMA history
policy and FP32 SogCLR estimator are unchanged.

## Interpretation

The question is whether widening the range continues to improve short-run
validation, plateaus, or reduces performance. Inspect the combined three-metric
score, component metrics, epoch-1/2 changes, finite loss, zero-loss batches, and
AMP optimizer skips. Very cold endpoints can concentrate negative weights and
cause exponential underflow; finite FP32 math alone does not establish that an
extreme temperature is effective. A failed numerical run is a finding, not a
competitive score.

Both endpoints and the mean temperature change across configurations. This is a
range-screening experiment, not an isolation of cooling width, starting point,
or ending point. Use single-endpoint or fixed-mean tests for those questions.

These are single-seed, small-validation-set measurements. The earlier small
screen ranked methods differently than the larger screen, so any apparent
diminishing-returns threshold here needs confirmation on the longer budget.
No result should be compared numerically to the professor's full protocol.

```bash
python -u scripts/run_cooling_suite.py --name cosine_range_short \
  --configs cosine_range_a_short.yaml cosine_range_b_short.yaml \
            cosine_range_c_short.yaml cosine_range_d_short.yaml
```

Append `--preflight` for data/config checks without training. Runs execute
sequentially and export combined metric and temperature plots. Estimated total
time is approximately 45–50 minutes including validation and checkpoint export.
Data and weights remain local. A detached process survives terminal closure,
but requires the laptop awake and WSL running.

## Launch record

Started November 17, 2026, at approximately 5:56 p.m. America/Chicago.
All four data/config preflight checks and 22 automated tests passed, including
finite hard-negative loss/gradient checks at all four cold endpoints. Actual
startup confirmed GPU activity and the correct short dataset/batch counts.

- Suite: `results/cosine_range_short_20261117T235652Z_a2f7d9/suite.json`.
- Console log: `results/launches/cosine_range_short_20261117T235649Z.log`.
- Process record: `results/launches/latest_cosine_range_short.json`.
- First run: `results/20261117T235655Z_cosine_range_015_0025_2e20b_1a8dac`.

This is a startup record, not completed results. Comparison exports include
both best and final scores, zero-loss batch counts, and skipped optimizer updates
so endpoint instability or final-epoch regression is not hidden by best selection.
