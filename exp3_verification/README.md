# Experiment 3 — Budget-constrained verification (Section 6)

Reproduces the historical ten-stream schedule-controlled (matched-query)
verification replay. The current manuscript's Table 4 reports the 540-stream
expansion (`exp5_verification_expansion/`); this directory preserves the
original replay for provenance, with `extended_validation/` auditing its
write accounting and strict event-internal recall.

## Run

```bash
cd exp3_verification/scripts
python schedule_controlled_ablation.py
```

## Inputs

- `data/synthetic/v4b/` streams and `v4b_latents/` MOMENT cache (see ../../DATA.md)
- the legacy controller module (`legacy/m4_r032_controller.py`, import only)

## Outputs

`results/verification_audit/` — per-stream write accounting and the
`schedule_controlled_ablation.csv` read by `figures/fig_verification_decoupling.py`.

## Note

The historical short-circuit implementation and the original query-selection
experiments (R030–R037) are preserved for provenance in the project archive;
the manuscript reports their values only in the Appendix as historical context.
