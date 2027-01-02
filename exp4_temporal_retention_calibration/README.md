# Experiment 4 — Event-internal retention metrics and calibration mechanism

Strict, availability-aware re-evaluation supporting the revised Section 5:
event-internal (strict) tail recall and forward point-level retention for the
real-world retention analysis under three temporal recall definitions
(Figure 3), the score-availability and contamination audit of the settle-drift
worked example (Figure 5), the calibration controls (Figure 6), and the strict
version of the representation-geometry comparison (Table 3).

## Key results

- Real-world persistence (fixed 69-event cohort): strict event-internal tail
  recall 0.419 (rolling) vs 0.979 (static), paired difference −0.561,
  95% CI [−0.700, −0.413] (series-cluster bootstrap, seed 20261229).
- Threshold-only calibration contrast (v6, C=8, L=1024, 20 seeds): strict tail
  recall 1.000 vs 0.156; the 0.004→1.996 threshold jump is explained by
  per-phase neighbor coverage (period 64, stride 32 → two phase grids; R8 has
  only 4 same-phase references, forcing the 5th neighbor to a phase-inverted
  window).
- Geometry table (strict): Prolonged-Anomaly comparison 0/0/0 across
  representations; Multi-Duration comparison 0.845 (raw) / 0.285 (statistical).

## Layout

- `scripts/` — `strict_metrics.py` (frozen metric definitions),
  `run_retention_audit.py`, `run_calibration_experiments.py`,
  `verification_replay.py`, `analyze_and_plot.py` (figures 3/5/6),
  `make_manifest.py`
- Aggregate CSVs at the top level (`REALDATA_STRICT_SUMMARY.csv`,
  `CALIBRATION_KEY_COMPARISONS.csv`, `TABLE3_STRICT_SUMMARY.csv`, …)
- `NEIGHBOR_DISTANCE_AUDIT.csv.gz` — per-neighbor distance audit
  (`gzip -d` to read)
- Detailed documentation (Chinese): `REPRODUCIBILITY.md`,
  `EXPERIMENT_HANDOFF.md`, `CALIBRATION_PROTOCOL.md`,
  `CALIBRATION_MECHANISM_REPORT.md`, `TEMPORAL_RETENTION_AUDIT.md`

Note: the detailed Chinese reports reference paths of the original analysis
workspace; the runnable entry points are the scripts listed above, which use
the repository-relative conventions described in the top-level README.
