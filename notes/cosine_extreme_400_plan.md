# Larger confirmation of cosine 0.03 → 0.0005

Run the strongest short-screen range on the established larger protocol:
51,200 CC3M pairs, seed 42, AdamW, two epochs of 400 batches at batch size 128.
There are 800 updates and 102,400 pair presentations. All settings match the
previous 0.015 → 0.0025 large run except name and temperature endpoints.

The half-cosine runs from 0.03 on batch 1 to 0.0005 on batch 800, without
restarting between epochs. Mean scheduled temperature is 0.01525. FP32 estimator
math, retained moving averages, the short learning-rate schedule, and laptop
runtime profile are unchanged. Cold-endpoint underflow/estimator lag remain
interpretation considerations; inspect zero-loss batches and AMP skips.

Validation remains 1,000 COCO images (5,001 captions), 5,000 ImageNet images,
and a single ImageNet prompt, evaluated at initialization and after each epoch.

## Reused references

1. Fixed 0.01: `results/20261116T234418Z_cooling_control_2e400b_a603db`.
2. Cosine 0.01 → 0.005: `results/20261117T025441Z_cooling_cosine_2e400b_75f1b4`.
3. Cosine 0.015 → 0.0025: `results/20261117T113648Z_cooling_cosine_wide_2e400b_4f9f41`.

Only the new configuration trains. The suite validates each saved reference's
protocol, training source, and packages before launch, and compares actual data
manifests and learning-rate histories before exporting the four-way comparison.
The user's reference to 0.015 → 0.025 is interpreted as the existing cooling
range 0.015 → 0.0025.

```bash
python -u scripts/run_cooling_suite.py --name cosine_extreme_2e400b \
  --configs cooling_cosine_extreme_400.yaml \
  --reuse-runs results/20261116T234418Z_cooling_control_2e400b_a603db \
              results/20261117T025441Z_cooling_cosine_2e400b_75f1b4 \
              results/20261117T113648Z_cooling_cosine_wide_2e400b_4f9f41
```

Append `--preflight` for setup checks only. Expected new-run duration is about
3 hours of training plus validation/export. The job runs detached; the laptop
must remain awake with WSL running.

## Planned interpretation

The short screen is a selection step, not independent confirmation. Evaluate
whether its advantage survives the larger training/validation protocol, using
both final and best-checkpoint scores and each component metric. Compare only
within this matched protocol, not against the smaller screen's absolute scores.

After reviewing this run, the next planned step is a different-seed matched
comparison of the 0.015 → 0.0025 and 0.03 → 0.0005 schedules. That replication is
not launched automatically by this suite. No claim of statistical significance
or full 30-epoch performance follows from the present single-seed experiment.

## Launch record

Started November 17, 2026, at approximately 8:41 p.m. America/Chicago.
All 23 automated tests and all three saved-reference checks passed. Startup
confirmed the configured training/validation counts and active GTX 1660 Ti use
during initialization validation. This records startup, not completed results.

- Suite: `results/cosine_extreme_2e400b_20261118T024146Z_05e5d2/suite.json`.
- New run: `results/20261118T024149Z_cooling_cosine_030_0005_2e400b_384ba2`.
- Console log: `results/launches/cosine_extreme_2e400b_20261118T024143Z.log`.
- Process record: `results/launches/latest_cosine_extreme_400.json`.

The fixed baseline and both earlier large cosine measurements are reused; only
the 0.03 → 0.0005 configuration is training. Different-seed runs remain a separate
follow-up after reviewing this result.
