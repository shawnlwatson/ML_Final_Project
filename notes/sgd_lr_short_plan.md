# Short SGD learning-rate screen at fixed temperature 0.01

The preceding larger SGD pair used initial learning rate 0.01, Nesterov momentum
0.9, weight decay 0.02, no warmup, and a two-epoch cosine learning-rate schedule.
Actual main-group learning rates were 0.01 in epoch 1 and 0.0050005 in epoch 2.
The temperature schedule and learning-rate schedule are separate mechanisms.

The new first-stage screen holds temperature at 0.01 and momentum at 0.9 while
varying initial learning rate. It uses the short budget: 2,560 training pairs,
2 epochs of 20 batches at batch size 128, seed 42, with 128 COCO validation images
and 1,000 ImageNet validation images. The existing data-selection seed remains
42. All non-learning-rate settings are matched, including the cosine LR decay
and minimum LR of 1e-6. Thus each chosen initial LR defines a whole LR schedule;
the learning rate is not held constant across both epochs.

`configs/sgd_lr_short.yaml` is the common short-run base. The suite's optional
`--vary-learning-rate` mode verifies that resolved configs differ only in name
and initial LR; normal temperature comparisons still require matching LR histories.
SGD plot labels and summaries include initial LR and momentum to distinguish runs.

After screening LR at fixed temperature 0.01, fixed-temperature controls at other
temperatures can help distinguish a good temperature value from a benefit of
cooling. Use matched optimizer hyperparameters for those subsequent comparisons.
Forty updates provide an early-behavior screen, not an optimizer convergence ranking.

## Selected initial learning rates

The selected grid is 0.001, 0.003, 0.01, and 0.03, all with momentum 0.9.
Every run uses fixed temperature 0.01; there is no temperature cooling in this
first-stage sweep. The inherited cosine learning-rate schedule remains enabled.

```bash
python -u scripts/run_cooling_suite.py --name sgd_lr_short --vary-learning-rate \
  --configs sgd_lr_0p001_short.yaml sgd_lr_0p003_short.yaml \
            sgd_lr_0p01_short.yaml sgd_lr_0p03_short.yaml
```

Append `--preflight` for checks without training. Runs execute sequentially;
estimated duration is approximately 45–50 minutes including validation/export.
The detached job requires the laptop awake with WSL running.

## Launch record

Started November 19, 2026, at approximately 8:44 a.m. America/Chicago.
All four data/config checks and 34 tests passed. Startup confirmed the correct
short data counts and active GTX 1660 Ti use. This records startup, not completed
results. Temperature is fixed throughout; only initial LR differs between runs.

- Suite: `results/sgd_lr_short_20261119T144500Z_19058c/suite.json`.
- Console log: `results/launches/sgd_lr_short_20261119T144457Z.log`.
- Process record: `results/launches/latest_sgd_lr_short.json`.
- First run: `results/20261119T144502Z_sgd_fixed_0p01_lr_0p001_299fc8`.

The user selected 0.001, 0.003, 0.01, and 0.03. Momentum remains 0.9 with
Nesterov enabled, weight decay 0.02, and both training/data-selection seeds 42.

## Recovered results

All four training runs finished. The original suite's export step stopped because
it required every attempted batch to execute an optimizer update. AMP skipped
one update in each of the 0.01 and 0.03 runs while reducing its gradient scale
from 65,536 to 32,768. This was a reporting failure after training, not a missing
training run. No training was repeated during recovery.

The combined plots and summaries are now in the suite's `comparison/` folder.
The original failed suite state is preserved in `suite_before_report_recovery.json`;
the updated suite is `completed_with_warnings` and records the original error,
recovery time, skip locations, and actual update counts. Raw model/metric files
remain unchanged. Future suites export finished runs with AMP skips as warnings
instead of hiding the whole comparison. Missing batches remain a fatal budget error.

| Initial LR | Best combined validation (%) | Final combined validation (%) | Executed updates | AMP skips |
|---|---:|---:|---:|---:|
| 0.001 | 0.5208 | 0.5208 | 40 | 0 |
| 0.003 | 0.7813 | 0.5208 | 40 | 0 |
| 0.010 | 0.8479 | 0.5208 | 39 | 1 (batch 4) |
| 0.030 | 0.5875 | 0.5208 | 39 | 1 (batch 7) |

All final retrieval R@1 values were 0.78125% in both directions and final
ImageNet top-1 was 0%, yielding the same final combined score. The falling
training loss did not translate into useful validation progress. These short
results do not identify a meaningful best LR; do not select 0.01 merely because
of its small epoch-1 peak. Also account for the 39-versus-40 actual update counts.
Further diagnosis or a longer calibration budget would be needed before using
this screen to choose optimizer hyperparameters.
