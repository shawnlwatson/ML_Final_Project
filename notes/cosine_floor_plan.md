# Matched floor comparison at starting temperature 0.03

Train two new cosine schedules, both starting at 0.03:

- `cosine_0p03_0p0025.yaml`: cosine_0.03_0.0025.
- `cosine_0p03_0p005.yaml`: cosine_0.03_0.005.

The existing 0.03 → 0.0005 result is reused. All runs use the established
51,200-pair, seed-42, AdamW protocol: 2 epochs × 400 batches × 128, with the
same data selection, batch order, initialization, augmentation, learning-rate
schedule, retained EMA, and laptop runtime settings. Validation stays at 1,000
COCO images and 5,000 ImageNet images with one ImageNet prompt.

Only temperature floor and experiment name change from the completed extreme
run. Each cosine schedule spans all 800 updates without restarting at epoch 2.
Changing the floor also changes the trajectory and mean temperature, including
the temperature at the epoch boundary; it does not isolate the final batch alone.

The hypothesis is that retaining the warm start but avoiding the extremely cold
late stage preserves early gains and sustains second-epoch validation progress.
Compare final and best scores, component metrics, and epoch-1-to-2 gains against
the completed 0.03 → 0.0005 run and the earlier 0.015 → 0.0025 schedule.
These remain single-seed development tests; a second-seed replication follows
review of this floor comparison, rather than starting automatically.

## Naming

Legend labels are derived directly from temperature settings, e.g.
`cosine_0.03_0.0025`, `cosine_0.03_0.005`, and `fixed_0.01`. Budget suffixes and
random run identifiers are omitted from legends. Summary files include a readable
`experiment` column; full run IDs remain for provenance. On-disk config/run names
use `p` for decimal points to satisfy the existing safe filename validator.
Existing saved-run configurations and model weights are not renamed or edited.

## Launch command

```bash
python -u scripts/run_cooling_suite.py --name cosine_floor_comparison \
  --configs cosine_0p03_0p0025.yaml cosine_0p03_0p005.yaml \
  --reuse-runs results/20261116T234418Z_cooling_control_2e400b_a603db \
              results/20261117T025441Z_cooling_cosine_2e400b_75f1b4 \
              results/20261117T113648Z_cooling_cosine_wide_2e400b_4f9f41 \
              results/20261118T024149Z_cooling_cosine_030_0005_2e400b_384ba2
```

Append `--preflight` for checks only. Only the two new runs train. Estimated
duration: about 6 hours of training plus validation/export. Keep the laptop
awake with WSL running; the detached job survives terminal closure.

## Launch record

Started November 18, 2026, at approximately 5:38 a.m. America/Chicago. All 25
tests and all four reference-reuse checks passed. Startup confirmed active GPU
use and the 51,200-pair/400-batch-per-epoch data configuration.

- Suite: `results/cosine_floor_comparison_20261118T113843Z_d9b6a5/suite.json`.
- Log: `results/launches/cosine_floor_20261118T113838Z.log`.
- Process record: `results/launches/latest_cosine_floor.json`.
- First run: `results/20261118T113846Z_cosine_0p03_0p0025_e17805`.

Only the two new floor configurations train; the four references are reused.
This is a startup record, not completed results. Five completed suite comparison
plot sets and three selected local report sets were regenerated with the clean
labels. Historical configs, raw metric logs, and checkpoints were preserved.
