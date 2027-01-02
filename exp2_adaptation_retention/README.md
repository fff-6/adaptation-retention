# Experiment 2 — Adaptation–retention mechanism (Section 5)

Reproduces the controlled-stream mechanism analysis and its real-world
validation. Current manuscript figures from these experiments: Figure 4
(memory contamination and detection across controlled time scales) and the
score-availability worked example (Figure 5). The real-world retention
analysis (Figure 3), calibration controls (Figure 6), and strict
representation-geometry values (Table 3) are produced by
`exp4_temporal_retention_calibration/`; the original-protocol runs below remain
their provenance.
calibration contrast, and the calibration audits reported in the Appendix.

## Run order

```bash
cd exp2_adaptation_retention/scripts
python make_synthetic.py               # 1. regenerate v2/v4b/v6/v7 streams (CPU)
python replay_memory_dynamics.py       # 2. capacity-respecting replays (Figure 4) -> results/memory_replay/
python reconstruct_trajectories.py     # 3. within-event trajectory case (Figure 5)
python mechanism_checks.py             # 4. adaptation arms + threshold-only replay
python realdata_tail_recall.py         # 5. original-protocol real-data analysis (strict version: exp4)
python calibration_audit.py            # 6. calibration audit (Appendix: self-/index-excluded variants)
python extract_absorption_ratios.py    # 7. score-attenuation ratios from archived trajectories
```

## Inputs

- Synthetic suites (step 1, or the archive) and their latent caches (see ../../DATA.md)
- `data/tsbadu_latents/` + labels for step 5
- `legacy/results/` archived experiment CSVs (r021, r043, r045)

## Outputs

`results/` — memory_replay/, trajectory CSVs, threshold_only_*,
adaptation_retention_*, realdata_tailrecall/, calibration_audit/.
