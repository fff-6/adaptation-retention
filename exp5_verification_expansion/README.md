# Experiment 5 — Verification expansion (Section 6.3)

Scaled-up evaluation of matched-query verdict propagation on 540 independent
synthetic streams (54 condition cells × 10 streams), extending the ten-stream
historical replay of Experiment 3.

## Key results (B = 8, main paired comparison, n = 540)

- Anomalous writes per stream: 29.09 → 4.22; mean memory contamination
  0.247 → 0.073 (paired difference −0.174, 95% CI [−0.185, −0.163]).
- Strict tail recall: 0.416 → 0.456, paired difference +0.040
  (95% CI [0.027, 0.054]); 57 streams improved, 469 unchanged, 14 decreased.
  Gains concentrate in particular anomaly conditions.
- Cost: 6.78 fewer normal writes per stream; normal-admission rate drops by
  6.4 percentage points. Normal-point FPR difference interval crosses zero.

Bootstrap: 20,000 paired resamples over independent streams, seed 20270102.

## Layout

- `scripts/` — `generate_streams.py`, `verification_core.py`,
  `run_experiments.py`, `build_paired_analysis.py`, `analyze`/reporting and
  `plot_results.py` (Figure 8, appendix robustness figure, supplementary
  panels)
- Aggregate results: `STREAM_LEVEL_RESULTS.csv`, `PAIRED_COMPARISON.csv`,
  `STATISTICAL_SUMMARY.csv`, `ROBUST_STREAM_LEVEL_RESULTS.csv`,
  `MECHANISM_*.csv`, `REPRESENTATIVE_CASES.csv`, `TRAJECTORY_MANIFEST.csv`
- `FIGURE_DATA/` — plotting tables; `FIGURES/` — generated figures (PDF)
- Design and statistics docs (frozen before analysis): `EXPERIMENT_DESIGN.md`,
  `STATISTICAL_ANALYSIS.md`, `MECHANISM_ANALYSIS.md`,
  `FINAL_EXPERIMENT_REPORT.md`, `REPRODUCIBILITY.md`,
  `ORIGINAL_REPLAY_AUDIT.md`
- Not shipped (regenerable): `data/` (~11 GB synthetic streams and caches),
  `trajectories/` (~85 MB per-run trajectories)
