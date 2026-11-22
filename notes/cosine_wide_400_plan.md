# Wider cosine cooling screen

One new run with the previous 2-epoch × 400-batch × 128 budget. Same 51,200
CC3M pairs, seed 42, AdamW, learning-rate schedule, initialization procedure,
laptop runtime settings, retained-EMA history policy, and enlarged validation
(1,000 COCO images and 5,000 ImageNet images; one ImageNet prompt).

New temperature schedule: half-cosine **0.015 → 0.0025** across all 800 updates.
Both `training.temp` and `temperature.start` are set to 0.015 so the estimator
and schedule agree. No restart at the epoch boundary.

Compared with the preceding 0.01 → 0.005 cosine run, the start is 50% warmer,
the endpoint is 50% colder, and the temperature span is 2.5 times larger. The
alternative 0.02 → 0.002 is deferred: the requested moderate extension is
already a substantial change. Lower temperatures concentrate negative-example
weights more strongly and can increase sensitivity to false negatives and
numerical/estimator-history effects. Guarded FP32 loss math is unchanged.

The discrete mean temperature also rises from 0.0075 to 0.00875. This test changes
both endpoints and average temperature exposure; it cannot identify which
component causes any difference. A fixed-temperature control at 0.00875 or
one-endpoint-at-a-time tests would be separate follow-ups, not automatically run.

## Reused measured references

- Fixed 0.01: `results/20261116T234418Z_cooling_control_2e400b_a603db`.
- Cosine 0.01 → 0.005: `results/20261117T025441Z_cooling_cosine_2e400b_75f1b4`.

The suite verifies training-source files, installed packages, and the recorded
data/evaluation protocol against each reference before starting. It then verifies
the actual data manifests and learning-rate histories before generating the
combined comparison. The two references are reused, not retrained. Individual
config/source archives can differ because new configuration and orchestration
files have been added; the checked encoder/loss/training/schedule source must match.

```bash
python -u scripts/run_cooling_suite.py --name cosine_wide_2e400b \
  --configs cooling_cosine_wide_400.yaml \
  --reuse-runs results/20261116T234418Z_cooling_control_2e400b_a603db \
              results/20261117T025441Z_cooling_cosine_2e400b_75f1b4
```

Append `--preflight` to check without training. Estimated cost for the single
new run: approximately 3 hours of training, plus validation and export.
These are single-seed development comparisons, not full assignment results.

## Launch record

Started November 17, 2026, at approximately 6:36 a.m. America/Chicago.
All 20 tests and reference-reuse preflight checks passed. Startup confirmed the
GTX 1660 Ti actively processing initialization validation. Only the new wide
cosine variant is training; both earlier results are reused.

- Suite: `results/cosine_wide_2e400b_20261117T113644Z_6999fb/suite.json`.
- New run: `results/20261117T113648Z_cooling_cosine_wide_2e400b_4f9f41`.
- Console log: `results/launches/cosine_wide_2e400b_20261117T113642Z.log`.
- Process record: `results/launches/latest_cosine_wide_400.json`.

This records startup, not completed results. The detached job continues after
terminal closure but requires the laptop awake and WSL running.
