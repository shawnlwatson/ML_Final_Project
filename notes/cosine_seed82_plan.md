# Seed-82 replication of cosine_0.03_0.005

One new training run: `configs/cosine_0p03_0p005_seed82.yaml`.
51,200 training pairs, 2 epochs × 400 batches × 128, AdamW, cosine temperature
0.03 → 0.005 over 800 updates. Other optimizer, learning-rate, model, runtime,
EMA-history, and evaluation settings match the completed seed-42 winner.

## Seed separation

- Training seed: **82**, changing projection-head initialization, minibatch
  shuffling, random image augmentation, and dropout.
- Data-selection seed: **42**, preserving the same 51,200 CC3M pairs, 1,000 COCO
  images (5,001 captions), and 5,000 ImageNet validation images.

This tests optimization/initialization repeatability on fixed selected data. It
does not test robustness to choosing a different training subset. Previously one
seed controlled both data selection and training; `data_seed` is now an optional
override. Without it, existing configurations retain their previous behavior.
Training and validation data remain separate throughout.

Reference: `results/20261118T144909Z_cosine_0p03_0p005_5c467c`.
The reference is reused, not retrained. Its final combined score was 20.0254%.
Reference checks enforce matched settings, packages, model/loss/schedule source,
and selected data. An AST check requires identical experiment execution code
apart from data-selection plumbing, whose output manifest is checked explicitly.

Only this cosine run is launched. A matching seed-82 fixed-temperature baseline
would be needed to confirm that its improvement over baseline repeats under the
new training seed. Comparing the candidate's absolute scores across seeds alone
does not establish a seed-independent lift over baseline or statistical significance.

## Commands and outputs

```bash
python scripts/run_seed_replication.py --preflight
python -u scripts/run_seed_replication.py
```

The wrapper trains the new configuration, verifies matched examples and learning
rates, and generates comparison plots labeled with seed 42/82. Cross-seed plotting
is explicitly enabled only after checking identical data and non-seed protocol.
The normal suite/plot guards continue to reject accidental cross-seed pooling.

Expected duration is approximately 3 hours of training plus validation/export.
The detached job requires the laptop awake with WSL running. Full-size or
30-epoch experiments are not launched automatically after this replication.

## Launch record

Started November 18, 2026, at approximately 1:51 p.m. America/Chicago.
All 29 tests passed. Preflight verified the saved reference, and actual startup
confirmed training seed 82, identical selected examples to seed 42, and active
GTX 1660 Ti use during initialization validation. This is a startup record,
not completed replication results.

- Suite: `results/seed_replication_20261118T195143Z_82dadb/suite.json`.
- New run: `results/20261118T195147Z_cosine_0p03_0p005_seed82_11d534`.
- Log: `results/launches/cosine_0p03_0p005_seed82_20261118T195141Z.log`.
- Process record: `results/launches/latest_cosine_seed82.json`.

Only cosine_0.03_0.005 with training seed 82 is running. The seed-42 cosine
reference is reused, and no fixed-temperature seed-82 baseline or larger training
run has been launched.
