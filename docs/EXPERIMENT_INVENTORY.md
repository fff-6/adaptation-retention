# Experiment inventory

The inventory below records reusable evidence located in the current workspace. Paths are relative to the workspace root. The table is generated from the initial repository scan and the author-maintained experiment notes; it does not assume that experiment identifiers alone define protocol details.

| Experiment | Scientific purpose | Data | Configuration | Cached artifacts | Available metrics | Reusable | Known issues |
|---|---|---|---|---|---|---|---|
| R027 Position | Position-dependent event diagnostics | synthetic v1/v2 caches | window KNN; 768-point prefill; mixed mapping saved | r027_p0_v3.csv | VUS-PR, whole-segment recall, window delay, FPR | Yes | Do not rename whole-segment recall as tail recall; mapping varies by output |
| R032 Position/controller | controller and position suite | synthetic + TSB-350 | controller scorer/policy combinations | r032_p0_controller_v3.csv; TSB NPZ shards | VUS-PR and switching diagnostics | Partial | Scorer and memory policy co-vary; TSB label-free result predates corrected mapping |
| R040 Prevalence controlled | event duration/count at matched mass | synthetic v5 | raw/stat features; static/rolling; W512 s32 C32 k5; symmetric and forward mappings | r040_p1_decouple.csv | VUS, tail recall, event detect, null permutation | Yes | 20 score permutations; no MOMENT inference in this suite |
| R041 Time-scale | memory contamination and time scale | synthetic v2/v4b + cached MOMENT/raw | rolling/beta; C grid; recorded mapping as in analysis | r041_p1_timescale.csv | contamination, tail recall, span, write rate, survival | Yes | absorption ratio unstable at near-zero heads; legacy replay scores include prefill chronology |
| R042 + corrected Section 4 | TSB benchmark temporal audit | 350-series score result cache; raw labels unavailable locally | six window configurations + two point baselines | section4_corrected/*.csv,jsonl,md | macro VUS, crop sensitivity, event misses/delays | Partial | No per-window scores/raw labels for new strict no-backfill or pre-alarm event reconstruction |
| R043 Capacity confirmation | capacity condition confirmation | synthetic v6 | raw/stats; static/rolling; W512 s32; 20 seeds | r043_p1_capacity.csv | tail recall, memory contamination, VUS | Yes | Pre-registered capacity-side recall criterion failed; reports differing threshold issues |
| R044 Window/stride | window overlap and replacement sensitivity | v2/v4b caches | window/stride/capacity sweep | r044_p1_ws.csv | tail recall, VUS, scale ratios | Yes | raw tail recall not monotonically organized by rho_m |
| R045 Drift-scale | benign drift adaptation vs anomaly retention | synthetic v7 | pure/anom variants; raw/stats; static/rolling; C32 | r045_p1_drift_scale.csv | post-drift FPR, tail recall, recovery, VUS | Yes | Pure/anomaly variants use disjoint seeds; raw thresholds saturate at near zero |
| R030/R031/R033/R037/R047 verification | query selection, propagation, purification and budget | synthetic v4b + pooled latents | simulated labels; B grids; propagation/P and VPR variants | r030/r031/r033/r037/r047 csv/logs | ERR, tail recall, contamination, query counts | Yes | Propagation short-circuits staging/query/flush; schedule-controlled replay added here |
| Real-data tail recall (2026-12-29) | Conditional persistent-event retention in real streams | TSB-AD-U cached latents and saved event/series CSVs | Static/rolling cosine 5-NN, W512 C32; rolling head recall >0.5 | results/realdata_tailrecall/*.csv; ../integration_2026-12-29/cluster_bootstrap.json | 161 candidates/80 series; 69 retained/34 series; tail recall .911/.368; 20,000 paired series-cluster bootstrap replicates | Yes | Label-conditioned initialization; no score backfill; FPR .253/.131 is a macro-average over 287 series; overall rolling score-ratio median .449, not .38 |
| Calibration audit (2026-12-29) | Calibration sensitivity on fixed rolling scores | Synthetic prolonged-anomaly and capacity suites; saved calibration_audit CSVs | Original prefix / query self-excluded / query-index-excluded schemes | results/calibration_audit/*.csv; ../integration_2026-12-29/calibration_window_provenance.csv | Primary threshold-only recall 1.000 to .113; offline index-excluded diagnostic to .054 | Yes | Index-excluded queries include post-event labeled-normal windows; support overlap up to 480 points; query-dependent references in leave-one-out variants. Not a prospective replacement protocol; no claim that k=5 removes self-match effects |

## Resource inventory

- Python 3.13.3; NumPy 2.3.5; pandas 2.3.3; SciPy 1.16.2; Matplotlib 3.10.7; statsmodels 0.14.5.
- PyTorch 2.9.0+cpu; CUDA unavailable; no encoder/model inference was run.
- LaTeX tools found: latexmk, XeLaTeX, pdfLaTeX, BibTeX.
- No active Python/LaTeX process was visible with `Get-Process`; WMI process and volume enumeration returned access denied.
- The workspace root is not a Git repository; no Git status could be recorded. A read-only nested third-party TSB-AD repository exists.
- Current manuscript/PDF snapshot is stored under `backup/`.

## Data availability check

- `data/tsbadu_latents/`: 350 NPZ files, sampled file keys `lat`, `starts`; no point labels or score arrays.
- `data/raw/`: empty.
- `data/synthetic/v2`, `v4b`, `v6`, `v7` and corresponding caches exist and support deterministic CPU replays.
- `refine-logs/section4_corrected/`: corrected full benchmark, per-series outcomes, event summary, warm-up crop, and mapping test reports exist.

Current integration audit: raw benchmark CSVs are read through the loader from the directory given by DRIFTGATE_DATA_DIR (see DATA.md). The earlier note about the workspace data/raw directory does not describe this external cache. This integration uses saved metrics and does not rerun model inference.

Final submission check (2026-12-29): Figure 2 completeness assertions and Figure 4 availability-time alignment were already present and retained. Figure 4 is scoped as a contamination/detection decoupling example. The verification raw-score gate and the distinct purification feedback-application order are now explicit; no new experiment was run.
