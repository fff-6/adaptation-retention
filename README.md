# When Adaptation Absorbs Anomalies

Reproducibility package for the manuscript

> **When Adaptation Absorbs Anomalies: Understanding the Adaptation–Retention Dilemma in Memory-Based Online Anomaly Detection**
> Kaishuo Zhang, Tianliang Lu, Zeyuan Han (manuscript under submission)

## What this study finds

Memory-based online anomaly detectors update their reference memory to track
distribution shifts, but the same updates can gradually absorb persistent
anomalies. This package reproduces the three lines of evidence behind that claim:

1. **Temporal evaluation audit (Section 4).** Across 350 real-world TSB-AD-U
   series, retrospectively assigning window scores to earlier time points
   increases macro-average VUS-PR by 45.9%–82.7% and reverses detector rankings.
2. **Adaptation–retention mechanism (Section 5).** Memory contamination is
   organized by anomaly duration relative to the memory-replacement time scale,
   but its detection consequences depend on representation geometry and score
   calibration — identical contamination can yield opposite detection outcomes,
   and the effect is also observed on real benchmark events.
3. **Budget-constrained verification (Section 6).** Simulated external
   verification with verdict propagation can eliminate anomalous memory writes,
   yet tail recall stays unchanged: memory integrity and sustained anomaly
   detectability are separate criteria.

## Repository layout

```
adaptation-retention/
├── exp1_temporal_consistency/   # Section 4 evidence (contribution 1)
│   ├── scripts/                 #   final-validation pipeline (+ frozen PROTOCOL.md)
│   └── results/                 #   aggregate audit tables (large per-event CSVs gzipped)
├── exp2_adaptation_retention/   # Section 5 evidence (contribution 2)
│   ├── scripts/                 #   synthetic generator, memory replays, geometry,
│   │                            #   threshold-only, real-data validation, calibration audit
│   └── results/
├── exp3_verification/           # Section 6 evidence (contribution 3)
│   ├── scripts/                 #   schedule-controlled (matched-query) verification replay
│   └── results/
├── figures/                     # scripts that regenerate every manuscript figure
├── legacy/                      # original experiment implementations (provenance;
│   │                            #   imported as libraries by the entry points above)
│   └── results/                 # archived experiment CSVs used as inputs
├── src/driftgate/               # shared library (scoring, latents, synthetic generators, TSB-AD IO)
├── data_preparation/            # one-off latent-cache extraction (GPU)
├── results/shared/              # cross-chapter tables (e.g., Table 1 source)
├── docs/                        # experiment inventory
├── DATA.md                      # how to obtain the 350-series benchmark and caches
└── third_party/                 # TSB-AD is fetched separately (see DATA.md)
```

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
python figures/fig3_memory_dynamics.py                                # regenerate Figure 3 from shipped CSVs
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

### Contribution 1 — temporal score assignment (Section 4)

| Manuscript item | Script(s) | Key inputs | Shipped results |
|---|---|---|---|
| Table 1 (forward vs retrospective VUS-PR, 350 series) | `legacy/section4_corrected/` → `exp1*/scripts/recover_and_compare.py` | `data/tsbadu_latents/`, TSB-AD-U labels | `results/shared/temporal_protocol_comparison.csv`, `legacy/results/section4_corrected/` |
| Supplementary Table S4 (event-level misses/delays/FPR) | `exp1*/scripts/summarize.py` | labels + recovered scores | `exp1*/results/benchmark_events_restored.csv.gz`, `event_detection_budgets.csv` |
| Table 2 (four assignment schemes, common interval) | `exp1*/scripts/recover_and_compare.py` (protocol step 4) | latents + labels | `exp1*/results/mapping_*.csv` |
| Label-independent / fixed-stride robustness | `exp1*/scripts/recover_and_compare.py` (protocol steps 5–6) | latents + labels | `exp1*/results/causal_eligibility.csv`, `mapping_macro_summary.csv` |

The frozen analysis protocol (seeds, eligibility rules, mapping definitions) is
`exp1_temporal_consistency/scripts/PROTOCOL.md`.

### Contribution 2 — contamination vs detectability (Section 5)

| Manuscript item | Script(s) | Key inputs | Shipped results |
|---|---|---|---|
| Figure 2 (real-world persistence analysis) | `exp2*/scripts/realdata_tail_recall.py` → `figures/fig_realdata_absorption.py` | latents + labels | `exp2*/results/realdata_tailrecall/` |
| Figure 3 (memory contamination dynamics, R²=0.833) | `exp2*/scripts/replay_memory_dynamics.py` → `figures/fig3_memory_dynamics.py` | synthetic suites + latents | `exp2*/results/memory_replay/` |
| Figure 4 (contamination without detection loss) | `exp2*/scripts/reconstruct_trajectories.py` → `figures/fig_absorption_dynamics.py` | `data/synthetic/v2*`, latents | `exp2*/results/trajectory_*.csv`, `anomaly_absorption_trajectory.npz` |
| Table 3 (representation geometry) | `legacy/m6_e02_e03_geometry.py` | `data/synthetic/{v4b,v6}*` | `legacy/results/e02_geometry.csv` |
| Calibration-only tail-recall contrast (1.000→0.113) | `exp2*/scripts/mechanism_checks.py` | `data/synthetic/v6` | `exp2*/results/threshold_only_*` |
| Adaptation-vs-retention arms (FPR 0.95→0; recall 1.0→0.043) | `exp2*/scripts/mechanism_checks.py` | `legacy/results/r045_p1_drift_scale.csv` | `exp2*/results/adaptation_retention_*` |
| Appendix calibration audits (self-excluded / index-excluded) | `exp2*/scripts/calibration_audit.py` | `data/synthetic/{v4b,v6}*` | `exp2*/results/calibration_audit/` |

### Contribution 3 — budget-constrained verification (Section 6)

| Manuscript item | Script(s) | Key inputs | Shipped results |
|---|---|---|---|
| Table 4 (matched-query write accounting, ERR→0, tail recall 0.50) | `exp3*/scripts/schedule_controlled_ablation.py` | `data/synthetic/v4b*` latents | `exp3*/results/verification_audit/` |

Supplementary visualizations from earlier manuscript versions are kept under
`figures/`: `fig_temporal_assignment.py` (Table 1 slope chart),
`fig_geometry_calibration.py` (Table 3 scatter), and
`fig_verification_decoupling.py` (matched-query paired panels).

## Reproducing figures without recomputation

All figure scripts run CPU-only against the shipped aggregate CSVs:

```bash
cd figures
for f in fig_temporal_assignment fig3_memory_dynamics fig_absorption_dynamics \
         fig_geometry_calibration fig_verification_decoupling fig_realdata_absorption; do
  python $f.py
done
```

## Data and compute notes

- The 350-series latent cache (~25 GB) and synthetic latent caches are **not**
  in this repository; see `DATA.md` for download/regeneration.
- All analysis entry points are CPU-only. Only the one-off latent extraction
  (`data_preparation/extract_latents.py`) benefits from a GPU.
- Statistical resampling uses seed `20261222` with 20,000 paired bootstrap draws.

## License and citation

Code is released under the MIT license (`LICENSE`). Third-party TSB-AD code is
distributed under its own license. If you use this package, please cite the
manuscript (see `CITATION.cff`).
