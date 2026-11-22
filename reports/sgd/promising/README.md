# SGD: promising

[Comparison chart](overview.png) · [All metrics](summary.csv)

Final score is measured after training; best score uses trained epochs only. Failed runs have no trained score.
Compare only within matching budget/protocol/seed panels. Screening results are historical evidence, not equivalent full-budget failures.

| Experiment | Seed | Budget | Final score | Best score | Decision |
|---|---:|---|---:|---:|---|
| [T fixed 0.01 · LR epoch cosine 0.01](../../../results/archive/runs/20261119T002609Z_sgd_fixed_0p01_055f35) | 42 | 2 × 400 | 7.453 | 7.453 | Retained SGD candidate or matched fixed-temperature control |
| [T cosine 0.03 → 0.005 · LR epoch cosine 0.01](../../../results/archive/runs/20261119T033741Z_sgd_cosine_0p03_0p005_5e5b5f) | 42 | 2 × 400 | 11.206 | 11.206 | Retained SGD candidate or matched fixed-temperature control |
| [T fixed 0.01 · LR fixed 0.01](../../../results/archive/runs/20261120T173852Z_sgd_fixed_0p01_constant_lr_0p01_2e400b_1efe18) | 42 | 2 × 400 | 5.353 | 5.966 | Retained SGD candidate or matched fixed-temperature control |
| [T fixed 0.01 · LR batch cosine 0.01 → 0.0001](../../../results/archive/runs/20261121T002604Z_sgd_lr_cosine_0p01_0p0001_2e400b_045f02) | 42 | 2 × 400 | 5.460 | 5.460 | Retained SGD candidate or matched fixed-temperature control |
| [T cosine 0.03 → 0.005 · LR fixed 0.01](../../../results/archive/runs/20261121T165336Z_sgd_fixed_lr_0p01_cosine_0p03_0p005_2e400b_1161f7) | 42 | 2 × 400 | 9.753 | 10.873 | Retained SGD candidate or matched fixed-temperature control |
| [T cosine 0.03 → 0.005 · LR batch cosine 0.01 → 0.0001](../../../results/archive/runs/20261121T200708Z_sgd_cosine_lr_0p01_0p0001_cosine_0p03_0p005_2e400b_578a1b) | 42 | 2 × 400 | 10.553 | 10.553 | Retained SGD candidate or matched fixed-temperature control |
