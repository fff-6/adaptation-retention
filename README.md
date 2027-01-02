# When Adaptation Absorbs Anomalies

Reproducibility package for the manuscript

> **When Adaptation Absorbs Anomalies: Understanding the Adaptation–Retention Dilemma in Memory-Based Online Anomaly Detection**
> Kaishuo Zhang, Tianliang Lu, Zeyuan Han (manuscript under submission)

## What this study finds

Memory-based online anomaly detectors adapt to distribution shifts by updating
their reference memory, but the same updates can gradually absorb persistent
anomalies. This package reproduces the three lines of evidence behind that claim:

1. **Temporal evaluation audit (Section 4).** Across 350 real-world TSB-AD-U
   series, retrospectively assigning window scores to earlier time points
   increases macro-average VUS-PR by 45.9%–82.7% and changes detector rankings.
2. **Adaptation–retention mechanism (Section 5).** Event-internal evaluation
   reveals substantial losses of sustained anomaly sensitivity under rolling
   memory in selected persistent real-world events. Memory contamination is
   organized by anomaly exposure relative to the memory-replacement time scale,
   while neighborhood geometry and calibration govern its detection
   consequences — insufficient phase coverage alone can produce an abrupt
   calibration-threshold jump.
3. **Budget-constrained verification (Section 6).** Across 540 independent
   synthetic streams, matched-query verdict propagation substantially reduces
   memory contamination (0.247 → 0.073); detection gains are concentrated in
   particular anomaly conditions and come with fewer normal admissions.

## Repository layout

```
adaptation-retention/
├── exp1_temporal_consistency/        # Section 4: benchmark audit (350 TSB-AD-U series)
├── exp2_adaptation_retention/        # Section 5: controlled memory dynamics (original protocols)
├── exp3_verification/                # Section 6: historical matched-query replay + extended audit
├── exp4_temporal_retention_calibration/  # Section 5: strict event-internal metrics,
│                                     #   calibration mechanism (Figures 3, 5, 6)
├── exp5_verification_expansion/      # Section 6.3: 540-stream verification expansion
├── figures/                          # figure scripts (regenerate manuscript figures)
├── legacy/                           # original experiment implementations (provenance)
├── src/driftgate/                    # shared library (scoring, latents, generators, TSB-AD IO)
├── data_preparation/                 # one-off latent-cache extraction (GPU)
├── results/shared/                   # cross-chapter tables
├── docs/                             # experiment inventory
├── DATA.md                           # how to obtain benchmark series and caches
└── third_party/                      # TSB-AD is fetched separately (see DATA.md)
```

Each `exp*` directory has its own README with run order and key results.

## Quickstart

```bash
# 1. environment (Python 3.11+)
pip install -r requirements.txt
git clone https://github.com/TheDatumOrg/TSB-AD third_party/TSB-AD   # benchmark toolkit

# 2. data — see DATA.md for all options
python exp2_adaptation_retention/scripts/make_synthetic.py            # synthetic suites (CPU, minutes)
#    TSB-AD-U labels + latent caches: download per DATA.md, or regenerate (GPU)

# 3. smoke test (CPU, minutes)
python exp2_adaptation_retention/scripts/mechanism_checks.py          # threshold-only + adaptation arms
python exp2_adaptation_retention/scripts/calibration_audit.py         # calibration-overlap robustness
python figures/plot_new_result_figures.py                             # Figure 2 with built-in value checks
```

Scripts resolve paths relative to the repository root; large data default to
`data/` and can be redirected with environment variables:

| Variable | Purpose | Default |
|---|---|---|
| `ADRD_DATA` | root for `tsbadu_latents/`, `synthetic/`, `raw/` | `./data` |
| `ADRD_TSBAD_RAW` | directory of TSB-AD-U label CSVs | `$ADRD_DATA/raw/TSB-AD-U` |
| `DRIFTGATE_DATA_DIR` | same, for the shared `driftgate.tsb` loader | `$ADRD_DATA/raw/TSB-AD-U` |
| `ADRD_REPO` | repository root override | auto-detected |

## Claim → evidence map

### Section 4 — temporal score assignment

| Manuscript item | Script(s) | Key inputs | Shipped results |
|---|---|---|---|
| Table 1 (forward vs retrospective VUS-PR, 350 series) | `legacy/section4_corrected/` → `exp1*/scripts/recover_and_compare.py` | `data/tsbadu_latents/`, TSB-AD-U labels | `results/shared/temporal_protocol_comparison.csv`, `legacy/results/section4_corrected/` |
| Figure 2 (assignment and ranking) | `figures/plot_new_result_figures.py` | shipped CSVs (built-in value checks) | `figures/fig_temporal_score_assignment.pdf` |
| Table 2 (four assignment schemes, common interval) | `exp1*/scripts/recover_and_compare.py` (protocol step 4) | latents + labels | `exp1*/results/mapping_*.csv` |
| Label-independent / fixed-stride robustness | `exp1*/scripts/recover_and_compare.py` (protocol steps 5–6) | latents + labels | `exp1*/results/causal_eligibility.csv`, `mapping_macro_summary.csv` |
| Supplementary Table S4 (event-level statistics) | `exp1*/scripts/summarize.py` | labels + recovered scores | `exp1*/results/benchmark_events_restored.csv.gz`, `event_detection_budgets.csv` |

The frozen analysis protocol is `exp1_temporal_consistency/scripts/PROTOCOL.md`.

### Section 5 — contamination, retention, and calibration

| Manuscript item | Script(s) | Key inputs | Shipped results |
|---|---|---|---|
| Figure 3 (real-world retention under three temporal recall definitions) | `exp4*/scripts/run_retention_audit.py` → `analyze_and_plot.py` | latents + labels | `exp4*/REALDATA_STRICT_SUMMARY.csv` |
| Figure 4 (memory contamination and detection across controlled time scales) | `exp2*/scripts/replay_memory_dynamics.py` → `figures/fig3_memory_dynamics.py` | synthetic suites + latents | `exp2*/results/memory_replay/` |
| Figure 5 (score availability and pre-update contamination, settle-drift case) | `exp2*/scripts/reconstruct_trajectories.py`; audit in `exp4*/scripts/` | `data/synthetic/v2*`, latents | `exp4*/FIGURE4_*.csv` |
| Figure 6 (calibration controls; phase-coverage mechanism) | `exp4*/scripts/run_calibration_experiments.py` → `analyze_and_plot.py` | `data/synthetic/v6` | `exp4*/CALIBRATION_*.csv` |
| Table 3 (matched pre-update contamination and recall under original calibration) | `legacy/m6_e02_e03_geometry.py`; strict re-score in `exp4*/scripts/` | `data/synthetic/{v4b,v6}*` | `legacy/results/e02_geometry.csv`, `exp4*/TABLE3_STRICT_SUMMARY.csv` |
| Threshold-only calibration contrast | `exp2*/scripts/mechanism_checks.py`; strict variant in `exp4*/scripts/` | `data/synthetic/v6` | `exp2*/results/threshold_only_*`, `exp4*/CALIBRATION_KEY_COMPARISONS.csv` |
| Appendix calibration audits (self-excluded / index-excluded) | `exp2*/scripts/calibration_audit.py` | `data/synthetic/{v4b,v6}*` | `exp2*/results/calibration_audit/` |

### Section 6 — budget-constrained verification

| Manuscript item | Script(s) | Key inputs | Shipped results |
|---|---|---|---|
| Table 4 (matched-query experiment at B=8, 540 streams, policies A/B/C) | `exp5*/scripts/run_experiments.py` → `build_paired_analysis.py` | regenerated streams (`exp5*/scripts/generate_streams.py`) | `exp5*/PAIRED_COMPARISON.csv`, `STATISTICAL_SUMMARY.csv` |
| Figure 7 (paired outcomes, 540 streams at B=8) | `exp5*/scripts/plot_results.py` | shipped CSVs | `exp5*/FIGURES/fig1_contamination_and_tail_paired.pdf` |
| Supplementary Figures S1/S2 (representative cases; robustness) | `exp5*/scripts/plot_results.py` | shipped CSVs | `exp5*/FIGURES/fig6_representative_window_mechanisms.pdf`, `fig5_robustness_configurations.pdf` |
| Historical 10-stream matched-query replay (provenance) | `exp3*/scripts/schedule_controlled_ablation.py`; audit in `exp3*/extended_validation/` | `data/synthetic/v4b*` latents | `exp3*/results/verification_audit/` |

Supplementary visualizations from earlier manuscript versions are kept under
`figures/`: `fig_temporal_assignment.py`, `fig_geometry_calibration.py`,
`fig_verification_decoupling.py`, `fig_absorption_dynamics.py`,
`fig_realdata_absorption.py`, and `fig_memory_integrity_decoupling`
(superseded by the strict and expanded analyses of Experiments 4–5).

## Data and compute notes

- The 350-series latent cache (~25 GB), the synthetic latent caches, and the
  540-stream expansion data (~11 GB) are **not** in this repository; see
  `DATA.md` for download/regeneration.
- All analysis entry points are CPU-only. Only the one-off latent extraction
  (`data_preparation/extract_latents.py`) benefits from a GPU.
- Statistical resampling: 20,000 paired bootstrap draws (seed 20261229 for
  retention/calibration analyses; seed 20270102 for the 540-stream expansion).
  Real-world events are resampled clustered by series.

## License and citation

Code is released under the MIT license (`LICENSE`). Third-party TSB-AD code is
distributed under its own license (Apache-2.0). If you use this package,
please cite the manuscript (see `CITATION.cff`).
