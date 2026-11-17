# Larger cosine cooling screen

Two sequential runs, both with AdamW, seed 42, 2 epochs of 400 batches at batch
size 128. Each epoch visits the same 51,200 CC3M pairs in a fresh seeded shuffle;
there are 800 updates and 102,400 pair presentations per run. No linear run.

- `configs/cooling_control_400.yaml`: temperature fixed at 0.01.
- `configs/cooling_cosine_400.yaml`: half-cosine 0.01 → 0.005 across 800 batches,
  without restarting at the epoch boundary.

All other training settings are shared with the initial two-epoch screen,
including its short cosine learning-rate schedule and no warmup. This is not the
first two epochs of the assignment's 30-epoch learning-rate schedule.

Validation is enlarged, identically for both runs: 1,000 COCO images (all their
captions) and 5,000 ImageNet images (five per class), with the same single-prompt
development evaluation. Validation occurs at initialization and after each
epoch. Scores are comparable between these two runs; the changed COCO candidate
pool means they are not directly comparable with the previous 128-image scores
or the professor's full-protocol benchmarks.

The retained-EMA history policy remains unchanged. Changing temperature makes
the stored estimator history approximate; see `cooling_experiments.md`.

## Purpose and decision

This is a stronger early-training screen, not a definitive test of 30-epoch
convergence. Inspect epoch-1 and epoch-2 scores and each component, not just the
training surrogate loss. If cosine remains behind, deprioritize this specific
cooling range and policy under the tested budget. If competitive, confirm with
another seed before expensive full training. A small difference on one seed
does not establish statistical significance, and a negative result does not
rule out warmer starts or other temperature-history policies.

Estimated training cost at the measured ~13.7 seconds/batch: about 3 hours/run,
6 hours total, plus validation, model loading, and checkpoint export.

```bash
python scripts/run_cooling_suite.py --name cosine_screen_2e400b \
  --configs cooling_control_400.yaml cooling_cosine_400.yaml --preflight

python -u scripts/run_cooling_suite.py --name cosine_screen_2e400b \
  --configs cooling_control_400.yaml cooling_cosine_400.yaml
```

Each run saves epoch-1/2, best, and last weights. These are model snapshots, not
exact training-resume checkpoints. A detached job survives a terminal closing;
it does not survive Windows/WSL shutdown or laptop sleep.

## Launch record

Launched November 16, 2026, at approximately 5:44 p.m. America/Chicago.
Baseline starts first; cosine starts automatically after it completes.

- Suite: `results/cosine_screen_2e400b_20261116T234415Z_ae434d/suite.json`.
- Persistent console log: `results/launches/cosine_2e400b_20261116T234412Z.log`.
- Launch/process record: `results/launches/latest_cosine_400.json`.
- Initial baseline run: `results/20261116T234418Z_cooling_control_2e400b_a603db`.

Startup verification confirmed the GTX 1660 Ti at 100% GPU utilization during
initialization validation, 51,200 selected training pairs, and 400 batches/epoch.
Both data preflight checks and all 17 tests passed before launch. This records
successful startup, not completed experiment results; consult suite/run status
files for progress and completion.

## Completed results

Both runs completed successfully on November 17, 2026, at approximately
12:05 a.m. America/Chicago. Total suite time was about 6 hours 21 minutes.

| Metric (%) | Fixed 0.01 | Cosine 0.01 → 0.005 | Cosine minus fixed (percentage points) |
|---|---:|---:|---:|
| Epoch-1 combined score | 13.5125 | 13.9326 | +0.4201 |
| Epoch-2 image → text R@1 | 23.1000 | 25.9000 | +2.8000 |
| Epoch-2 text → image R@1 | 16.2168 | 16.1568 | -0.0600 |
| Epoch-2 ImageNet top-1 | 13.5200 | 13.5000 | -0.0200 |
| Epoch-2 combined score | 17.6123 | 18.5189 | **+0.9067** |

Both methods selected epoch 2 as their best checkpoint. Each completed 800
successful optimizer updates with zero AMP skips. Data manifests, source
snapshots, initialization validation metrics, and learning-rate histories match.
Recorded temperature values match the expected 800-step schedules.

The final cosine advantage is concentrated in image-to-text retrieval: 28 more
correct queries among 1,000 images. Text-to-image retrieval differs by three
correct captions among 5,001 captions, and ImageNet by one among 5,000 images,
both slightly favoring the fixed control. Cosine's combined advantage was present
at both evaluated epochs, which justifies a second-seed replication before
changing the schedule or investing in full assignment training. This remains
single-seed early-training evidence, not proof of significance or a comparison
against the professor's differently evaluated 30-epoch benchmark.

Selected [figures and metrics](../reports/cosine_400/) are committed for GitHub
viewing. Full local logs, manifests, source snapshots, and model weights remain
in the ignored run/checkpoint directories.
