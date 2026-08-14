# Paper Results and Protocol Records

`main/` contains the matched-condition summary table, fixed condition lists,
metric JSON files, and paired class-level bootstrap outputs for the three main
datasets. `ablation/` records the 17-condition BBBC021 ablations and the
sampling-guidance comparison. `conditionwise/` contains per-condition FID/KID
summaries used for the condition-wise analyses, and `morphology/` contains the
released BBBC021 phenotype-distance summaries.

The main table uses the same local evaluator, fixed condition set, and
generated-image scale for each CellFlux/FReP-Flow comparison:

- BBBC021: 26 matched conditions and 7,119 generated images.
- RxRx1: matched fixed 100-condition protocol.
- JUMP/CPG0000: matched fixed 100-condition protocol.

`FIDo`/`KIDo` are overall metrics. `FIDc`/`KIDc` are averages over conditions.
All four metrics are lower-is-better; KID values in `main_results_summary.csv`
are shown after multiplication by 100.

The ablations are single-seed, short BBBC021 experiments. They support the
reported design choice but should not be presented as multi-seed statistical
significance. In particular, the current short-run `FRL + MTA-REPA` row does
not outperform FRL on the four image-quality aggregates; MTA-REPA is evaluated
as part of the complete framework rather than claimed as an isolated FID/KID
improvement.

Use `scripts/paired_class_bootstrap.py` to recompute the paired class-level
bootstrap summaries from the released JSON files.
