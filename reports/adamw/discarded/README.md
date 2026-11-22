# ADAMW: discarded

[Comparison chart](overview.png) · [All metrics](summary.csv)

Final score is measured after training; best score uses trained epochs only. Failed runs have no trained score.
Compare only within matching budget/protocol/seed panels. Screening results are historical evidence, not equivalent full-budget failures.

| Experiment | Seed | Budget | Final score | Best score | Decision |
|---|---:|---|---:|---:|---|
| [T fixed 0.01 · LR epoch cosine 0.0002](../../../results/archive/runs/20261116T215644Z_baseline_sogclr_adamw_dev_475265) | 42 | 1 × 8 | — | — | Execution failure; not evidence of trained performance |
| [T fixed 0.01 · LR epoch cosine 0.0002](../../../results/archive/runs/20261116T215733Z_baseline_sogclr_adamw_dev_c5cb55) | 42 | 1 × 8 | — | — | Execution failure; not evidence of trained performance |
| [T fixed 0.01 · LR epoch cosine 0.0002](../../../results/archive/runs/20261116T215838Z_baseline_sogclr_adamw_dev_cf00d3) | 42 | 1 × 8 | — | — | Execution failure; not evidence of trained performance |
| [T fixed 0.01 · LR epoch cosine 0.0002](../../../results/archive/runs/20261116T215955Z_baseline_sogclr_adamw_dev_f98a04) | 42 | 1 × 8 | — | — | Execution failure; not evidence of trained performance |
| [T fixed 0.01 · LR epoch cosine 0.0002](../../../results/archive/runs/20261116T220121Z_diagnostic_features_b0436f) | 42 | 1 × 8 | — | — | Execution failure; not evidence of trained performance |
| [T fixed 0.01 · LR epoch cosine 0.0002](../../../results/archive/runs/20261116T220155Z_diagnostic_layers_56ac43) | 42 | 1 × 8 | — | — | Execution failure; not evidence of trained performance |
| [T fixed 0.01 · LR epoch cosine 0.0002](../../../results/archive/runs/20261116T220252Z_diagnostic_native_conv_64af2b) | 42 | 1 × 8 | 1.142 | 1.142 | Archived screening/setup run; different budget, not selected for report comparison |
| [T fixed 0.01 · LR epoch cosine 0.0002](../../../results/archive/runs/20261116T220544Z_baseline_sogclr_adamw_dev_77494d) | 42 | 1 × 8 | 1.142 | 1.142 | Archived screening/setup run; different budget, not selected for report comparison |
| [T fixed 0.01 · LR epoch cosine 0.0002](../../../results/archive/runs/20261116T220924Z_baseline_sogclr_adamw_dev_7766d2) | 42 | 1 × 8 | 1.142 | 1.142 | Archived screening/setup run; different budget, not selected for report comparison |
| [T fixed 0.01 · LR epoch cosine 0.0002](../../../results/archive/runs/20261116T225111Z_cooling_control_2e20b_c3210e) | 42 | 2 × 20 | 3.098 | 3.098 | Archived screening/setup run; different budget, not selected for report comparison |
| [T linear 0.01 → 0.005 · LR epoch cosine 0.0002](../../../results/archive/runs/20261116T230255Z_cooling_linear_2e20b_cd6cf4) | 42 | 2 × 20 | 2.648 | 2.648 | Archived screening/setup run; different budget, not selected for report comparison |
| [T cosine 0.01 → 0.005 · LR epoch cosine 0.0002](../../../results/archive/runs/20261116T231434Z_cooling_cosine_2e20b_8eece9) | 42 | 2 × 20 | 2.752 | 2.752 | Archived screening/setup run; different budget, not selected for report comparison |
| [T cosine 0.015 → 0.0025 · LR epoch cosine 0.0002](../../../results/archive/runs/20261117T235655Z_cosine_range_015_0025_2e20b_1a8dac) | 42 | 2 × 20 | 3.960 | 3.960 | Archived screening/setup run; different budget, not selected for report comparison |
| [T cosine 0.02 → 0.002 · LR epoch cosine 0.0002](../../../results/archive/runs/20261118T000831Z_cosine_range_020_0020_2e20b_10e1dc) | 42 | 2 × 20 | 4.942 | 4.942 | Archived screening/setup run; different budget, not selected for report comparison |
| [T cosine 0.025 → 0.001 · LR epoch cosine 0.0002](../../../results/archive/runs/20261118T002008Z_cosine_range_025_0010_2e20b_2b48d1) | 42 | 2 × 20 | 6.981 | 6.981 | Archived screening/setup run; different budget, not selected for report comparison |
| [T cosine 0.03 → 0.0005 · LR epoch cosine 0.0002](../../../results/archive/runs/20261118T003144Z_cosine_range_030_0005_2e20b_01aa9b) | 42 | 2 × 20 | 9.004 | 9.004 | Archived screening/setup run; different budget, not selected for report comparison |
| [T cosine 0.03 → 0.0005 · LR epoch cosine 0.0002](../../../results/archive/runs/20261118T024149Z_cooling_cosine_030_0005_2e400b_384ba2) | 42 | 2 × 400 | 16.779 | 16.779 | Extreme temperature floor underperformed the fixed-temperature control |
