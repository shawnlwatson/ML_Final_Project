# SGD: discarded

[Comparison chart](overview.png) · [All metrics](summary.csv)

Final score is measured after training; best score uses trained epochs only. Failed runs have no trained score.
Compare only within matching budget/protocol/seed panels. Screening results are historical evidence, not equivalent full-budget failures.

| Experiment | Seed | Budget | Final score | Best score | Decision |
|---|---:|---|---:|---:|---|
| [T fixed 0.01 · LR epoch cosine 0.001](../../../results/archive/runs/20261119T144502Z_sgd_fixed_0p01_lr_0p001_299fc8) | 42 | 2 × 20 | 0.521 | 0.521 | Archived screening/setup run; different budget, not selected for report comparison |
| [T fixed 0.01 · LR epoch cosine 0.003](../../../results/archive/runs/20261119T145642Z_sgd_fixed_0p01_lr_0p003_e4b128) | 42 | 2 × 20 | 0.521 | 0.781 | Archived screening/setup run; different budget, not selected for report comparison |
| [T fixed 0.01 · LR epoch cosine 0.01](../../../results/archive/runs/20261119T150817Z_sgd_fixed_0p01_lr_0p01_d8a6d9) | 42 | 2 × 20 | 0.521 | 0.848 | Archived screening/setup run; different budget, not selected for report comparison |
| [T fixed 0.01 · LR epoch cosine 0.03](../../../results/archive/runs/20261119T151952Z_sgd_fixed_0p01_lr_0p03_10e398) | 42 | 2 × 20 | 0.521 | 0.588 | Archived screening/setup run; different budget, not selected for report comparison |
| [T fixed 0.01 · LR epoch cosine 0.003](../../../results/archive/runs/20261119T173406Z_sgd_fixed_0p01_lr_0p003_medium_d0e4f2) | 42 | 2 × 100 | 0.360 | 0.360 | Archived screening/setup run; different budget, not selected for report comparison |
| [T fixed 0.01 · LR epoch cosine 0.01](../../../results/archive/runs/20261119T182851Z_sgd_fixed_0p01_lr_0p01_medium_b6a7c1) | 42 | 2 × 100 | 0.827 | 0.827 | Archived screening/setup run; different budget, not selected for report comparison |
| [T fixed 0.01 · LR epoch cosine 0.03](../../../results/archive/runs/20261119T192336Z_sgd_fixed_0p01_lr_0p03_medium_db7a82) | 42 | 2 × 100 | 1.427 | 1.427 | Archived screening/setup run; different budget, not selected for report comparison |
| [T fixed 0.01 · LR adaptive 0.03 (β=1e-06)](../../../results/archive/runs/20261119T223007Z_hyper_sgd_gpu_smoke_9278c3) | 42 | 1 × 2 | 3.750 | 3.750 | Archived screening/setup run; different budget, not selected for report comparison |
| [T fixed 0.01 · LR fixed 0.03](../../../results/archive/runs/20261119T223214Z_sgd_fixed_0p01_constant_lr_0p03_2e400b_f50bbe) | 42 | 2 × 400 | 0.080 | 0.220 | Constant LR 0.03 performed near chance |
| [T fixed 0.01 · LR adaptive 0.03 (β=1e-06)](../../../results/archive/runs/20261120T014732Z_hyper_sgd_fixed_0p01_lr0_0p03_2e400b_3c86a9) | 42 | 2 × 400 | — | — | Execution failure; not evidence of trained performance |
| [T fixed 0.01 · LR adaptive 0.01 (β=1e-07)](../../../results/archive/runs/20261120T142222Z_hyper_sgd_fixed_0p01_lr0_0p01_bounds_0p001_0p05_2e400b_8507e2) | 42 | 2 × 400 | 0.100 | 0.127 | Hypergradient configuration performed near chance |
| [T fixed 0.01 · LR batch cosine 0.003 → 0.0001](../../../results/archive/runs/20261120T211159Z_sgd_lr_cosine_0p003_0p0001_2e400b_d9c34b) | 42 | 2 × 400 | 2.153 | 2.153 | Batch cosine LR starting at 0.003 underperformed 0.01 |
