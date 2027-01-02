# Frozen calibration mechanism protocol

Frozen before outcome inspection for this supplementary experiment. Historical files and manuscript sources are read-only. All new outputs stay in this experiment directory.

## Questions and separation of effects

1. **Fixed original trajectory:** v6 `step_L1024_s060` through `s079`, raw z-normalized windows, W=512, s=32, C=8, unconditional FIFO. Calibration queries are windows 0–15. References are nested windows 0–15 (R16) and 8–15 (R8). k ∈ {1,3,4,5,7}. Scores are recomputed for each k, but memory states are identical because admission is unconditional. The original k=5 trajectory must reproduce the saved trajectory and recalls. This arm isolates calibration and k, not stride.
2. **Overlap sensitivity:** at k=5, repeat R8/R16 calibration with query self-entry excluded. This remains temporally overlapping and is not a prospective protocol.
3. **Prospective strict separation:** references are windows `0..R-1`; the same 16 calibration queries are windows `64..79`; detector initialization is the last eight queries (`72..79`); evaluation starts at window 80. For R ∈ {8,16,32} and s ∈ {16,24,32,64}, every reference support ends before every query support begins. No query or reference window overlaps the anomaly. All queries and initial-memory windows precede evaluation and anomaly onset. Thresholds use the same 16 query scores and 95th percentile + 1e-12.
4. **Prospective factors:** R ∈ {8,16,32} at s=32,k=5 for all backgrounds; s ∈ {16,24,32,64} at R=8,k=5 for all backgrounds; k × R interaction at s=32 for the original periodic background only. Duplicate configurations are run once and tagged with all design families. This is not a full Cartesian product.

## Prospective synthetic streams

- 20 original seeds 60–79; n=8192; one 1024-point mean-shift anomaly at [6144,7168). The shift is 3 times the pre-injection standard deviation of the first 1024 points.
- `original_periodic`: sin(2πt/64) + 0.5 sin(2π·3t/64) + Gaussian noise 0.05. The first 1024 pre-injection points and the region 2048–4095 must exactly match the corresponding v6 stream; the old v6 anomaly injection at 1024–2047 is intentionally absent from this longer-baseline control.
- `mixed_periodic`: period-64, period-96, and period-40 sinusoids with fixed phase offsets and amplitudes 1, 0.6, 0.35 plus Gaussian noise 0.05.
- `nonperiodic_ar1`: stochastic AR(1), φ=0.95, innovation standard deviation 0.2, x0=0. Grid-phase labels remain only descriptive time-grid labels and are not interpreted as physical signal phase.

## Outcomes

Report full query-reference cosine-distance matrices, nearest-rank sources, grid-phase and overlap flags, kth-neighbor distance summaries, thresholds, original window-overlap tail recall, event-internal tail recall, forward point tail recall, normal-window FPR, causal forward normal-point FPR, and anomaly-score-minus-threshold margins on event-internal tail windows. No future score backfilling is allowed. Undefined metrics are NaN, never zero.

The primary mechanism test is whether R8 leaves fewer than k same-phase candidates under the original periodic 64/32 structure, forcing an opposite-phase kth neighbor near cosine distance 2, while R16 supplies at least k. Alternative explanations must be evaluated from measured distances, background controls, self-exclusion, support overlap, and temporal separation rather than assumed away.
