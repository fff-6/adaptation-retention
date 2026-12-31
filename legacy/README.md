# Legacy experiment scripts (provenance)

These are the original experiment implementations. Two roles:

- **Libraries**: several entry points import them as modules
  (`m4_p0_audit2` scoring helpers and the frozen-anchor detector,
  `m4_r041_timescale` k-NN/window utilities, `m4_r032_controller` for the
  verification replay).
- **Provenance**: they produced the archived CSVs in `legacy/results/`
  (R041 time scale, R043 capacity, R044 windowing, R045 drift scale,
  E02/E03 geometry and label rules, R042/S4 benchmark corrections).

Only path resolution was modernized (repository-root and `ADRD_DATA`
environment overrides); experiment logic is unchanged. Outputs write to
`legacy/results/` instead of the original `refine-logs/`.

| Script | Original experiment |
|---|---|
| `m4_p0_audit2.py` | R042 full-benchmark audit (350 series, per-series scores) |
| `section4_corrected/` | S4 targeted correction of causal score assignment |
| `m4_r041_timescale.py` | R041 contamination time scale (heterogeneous suite) |
| `m4_r043_capacity.py` | R043 Anomaly Duration and Memory Capacity (v6, 20 seeds) |
| `m4_r044_ws.py` | R044 Window Length, Stride, and Memory Capacity sweep |
| `m4_r045_drift_scale.py` | R045 Benign Distribution Shifts: adaptation vs retention arms |
| `m6_e02_e03_geometry.py` | representation geometry (Table 3) + window-label rules (Table S2) |
| `m4_r032_controller.py` | persistence-controller and verification primitives |
| `summarize_evidence.py` | evidence summary generator (reporting tool) |
