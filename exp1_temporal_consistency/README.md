# Experiment 1 — Temporal consistency audit (Section 4)

Reproduces the benchmark evaluation audit on 350 TSB-AD-U series: forward vs
retrospective window-score assignment (Table 1), the four-scheme
common-interval comparison (Table 2), event-level detection statistics
(Table 3), and the label-independent / fixed-stride robustness protocols.

## Run order

```bash
cd exp1_temporal_consistency/scripts
python recover_and_compare.py     # recovers six window-score trajectories per series
python initial_checks.py          # controller cells, fallback accounting
python final_checks.py            # mapping contrasts and eligibility
python summarize.py               # event-level restoration (Supplementary Table S4 source)
python validate_delivery.py       # internal consistency checks
```

The frozen analysis protocol (step definitions, eligibility rules, resampling
seed) is `scripts/PROTOCOL.md`; read it before modifying anything.

## Inputs

- `data/tsbadu_latents/*.npz` and TSB-AD-U label CSVs (see ../../DATA.md)
- `legacy/results/section4_corrected/`, `legacy/results/r042_p0_audit2_per_series.csv`
- `legacy/results/section4_supplementary/`

## Outputs

Aggregate tables under `results/`. Four large per-event CSVs are gzipped;
`gzip -d results/*.csv.gz` before reading them directly.
