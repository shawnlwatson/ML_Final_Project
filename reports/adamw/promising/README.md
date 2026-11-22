# ADAMW: promising

[Comparison chart](overview.png) · [All metrics](summary.csv)

Final score is measured after training; best score uses trained epochs only. Failed runs have no trained score.
Compare only within matching budget/protocol/seed panels. Screening results are historical evidence, not equivalent full-budget failures.

| Experiment | Seed | Budget | Final score | Best score | Decision |
|---|---:|---|---:|---:|---|
| [T fixed 0.01 · LR epoch cosine 0.0002](../../../results/archive/runs/20261116T234418Z_cooling_control_2e400b_a603db) | 42 | 2 × 400 | 17.612 | 17.612 | Temperature candidate, matched control, or seed replication |
| [T cosine 0.01 → 0.005 · LR epoch cosine 0.0002](../../../results/archive/runs/20261117T025441Z_cooling_cosine_2e400b_75f1b4) | 42 | 2 × 400 | 18.519 | 18.519 | Temperature candidate, matched control, or seed replication |
| [T cosine 0.015 → 0.0025 · LR epoch cosine 0.0002](../../../results/archive/runs/20261117T113648Z_cooling_cosine_wide_2e400b_4f9f41) | 42 | 2 × 400 | 18.706 | 18.706 | Temperature candidate, matched control, or seed replication |
| [T cosine 0.03 → 0.0025 · LR epoch cosine 0.0002](../../../results/archive/runs/20261118T113846Z_cosine_0p03_0p0025_e17805) | 42 | 2 × 400 | 19.386 | 19.386 | Temperature candidate, matched control, or seed replication |
| [T cosine 0.03 → 0.005 · LR epoch cosine 0.0002](../../../results/archive/runs/20261118T144909Z_cosine_0p03_0p005_5c467c) | 42 | 2 × 400 | 20.025 | 20.025 | Temperature candidate, matched control, or seed replication |
| [T cosine 0.03 → 0.005 · LR epoch cosine 0.0002](../../../results/archive/runs/20261118T195147Z_cosine_0p03_0p005_seed82_11d534) | 82 | 2 × 400 | 20.792 | 20.792 | Temperature candidate, matched control, or seed replication |
