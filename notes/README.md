# Experiment notebook

Record a hypothesis before changing a baseline setting. Link observations to run IDs.

| Date | Run ID | Hypothesis / change | Observation | Next step |
|---|---|---|---|---|

Local development runs use fixed subsets and are not full-protocol assignment scores.
The professor-provided full-protocol benchmarks are recorded in
[references/README.md](../references/README.md): CLIP 14.22% and SogCLR 16.55%
average. The local development run is a pipeline check, not a reproduction of
those full-protocol results.
Do not compare raw loss values across different loss functions; compare validation
metrics under the same data and evaluation protocol.

Implementation observation: this repository's SogCLR loss uses the current batch
statistics directly during epoch 0, then applies its gamma moving average from
epoch 1 onward. A one-epoch run cannot measure the effect of changing gamma.
Use at least two epochs when testing that parameter.
