"""Create auditable, isolated evidence tables/reports from existing result files."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
OVN = ROOT / "paper_rewrite" / "overnight_validation"
RESULTS = OVN / "results"
REPORTS = OVN / "reports"
FIGS = OVN / "figures"
for p in (RESULTS, REPORTS, FIGS):
    p.mkdir(parents=True, exist_ok=True)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def bootstrap_ci(values, seed=20261208, n_boot=20000):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def temporal_audit():
    base = ROOT / "refine-logs" / "section4_corrected"
    bench = pd.read_csv(base / "CORRECTED_BENCHMARK_RESULTS.csv")
    warm = pd.read_csv(base / "CORRECTED_WARMUP.csv")
    ev = pd.read_csv(base / "CORRECTED_EVENT_STATISTICS.csv")
    per = pd.read_csv(base / "CORRECTED_PER_SERIES_RESULTS.csv")
    rows = []
    window_detectors = set(bench.loc[bench.detector.isin([
        "static_knn", "frozen_anchor", "rolling_knn", "memstream_beta",
        "raw_static_knn", "raw_rolling_knn"]), "detector"])
    for _, r in bench.iterrows():
        b = {"detector": r.detector, "n_series_full": 350,
             "n_series_crop": 349, "mapping": "not applicable" if r.detector not in window_detectors else "forward vs retrospective",
             "corrected_forward_mean": r.corrected_forward,
             "corrected_retrospective_mean": r.corrected_retro,
             "corrected_mapping_inflation_pct": r.corrected_inflation_pct,
             "ranking_forward": np.nan, "ranking_retrospective": np.nan,
             "paired_full_forward_mean": np.nan, "paired_full_retrospective_mean": np.nan,
             "paired_full_mapping_inflation_pct": np.nan,
             "crop_forward_mean": np.nan, "crop_retrospective_mean": np.nan,
             "crop_mapping_inflation_pct": np.nan, "crop_delta_inflation_pp": np.nan,
             "crop_minus_full_forward": np.nan,
             "crop_minus_full_retrospective": np.nan,
             "paired_wilcoxon_forward_vs_original_p": r.wilcoxon_p_fwd,
             "forward_correction_win_rate": r.win_rate_fwd,
             "source": "refine-logs/section4_corrected/CORRECTED_BENCHMARK_RESULTS.csv"}
        if r.detector in window_detectors:
            w = warm[warm.config.eq(r.detector)]
            causal = w[w.mapping.eq("causal")]
            symmetric = w[w.mapping.eq("symmetric")]
            if len(causal) and len(symmetric):
                cf, cr = float(causal.iloc[0].mean_crop_corr), float(symmetric.iloc[0].mean_crop_corr)
                pf, pr = float(causal.iloc[0].mean_full_corr), float(symmetric.iloc[0].mean_full_corr)
                b.update(crop_forward_mean=cf, crop_retrospective_mean=cr,
                         crop_mapping_inflation_pct=(cr - cf) / cf * 100,
                         paired_full_forward_mean=pf, paired_full_retrospective_mean=pr,
                         paired_full_mapping_inflation_pct=(pr - pf) / pf * 100,
                         crop_delta_inflation_pp=(cr - cf) / cf * 100 - (pr - pf) / pf * 100,
                         crop_minus_full_forward=cf - pf,
                         crop_minus_full_retrospective=cr - pr)
        rows.append(b)
    out = pd.DataFrame(rows)
    # Rankings are from the corrected benchmark's macro means, among six window methods only.
    mask = out.detector.isin(window_detectors)
    out.loc[mask, "ranking_forward"] = out.loc[mask, "corrected_forward_mean"].rank(ascending=False, method="min")
    out.loc[mask, "ranking_retrospective"] = out.loc[mask, "corrected_retrospective_mean"].rank(ascending=False, method="min")
    out.to_csv(RESULTS / "temporal_protocol_comparison.csv", index=False)
    ev.to_csv(RESULTS / "event_summary_reused.csv", index=False)
    # Paired series-level mapping differences and bootstrap intervals, where per-series metrics exist.
    per_rows = []
    for detector in sorted(window_detectors):
        fwd = per[f"c_{detector}__causal"].to_numpy(float)
        retro = per[f"c_{detector}__symmetric"].to_numpy(float)
        valid = np.isfinite(fwd) & np.isfinite(retro)
        diff = retro[valid] - fwd[valid]
        ci = bootstrap_ci(diff, seed=20261208 + len(per_rows))
        try:
            p = stats.wilcoxon(retro[valid], fwd[valid]).pvalue
        except ValueError:
            p = np.nan
        per_rows.append({"detector": detector, "n_series": int(valid.sum()),
                         "mean_paired_retro_minus_forward": float(np.mean(diff)),
                         "median_paired_retro_minus_forward": float(np.median(diff)),
                         "bootstrap_95_ci_low": ci[0], "bootstrap_95_ci_high": ci[1],
                         "paired_wilcoxon_p": p,
                         "source": "refine-logs/section4_corrected/CORRECTED_PER_SERIES_RESULTS.csv"})
    pd.DataFrame(per_rows).to_csv(RESULTS / "temporal_paired_inference.csv", index=False)
    crop_infl = out.loc[mask, "crop_mapping_inflation_pct"].dropna()
    full_infl = out.loc[mask, "corrected_mapping_inflation_pct"]
    crop_delta = out.loc[mask, "crop_delta_inflation_pp"].dropna()
    report = f"""# Temporal evaluation report

## Reused corrected evidence

The corrected benchmark contains 350 series and six window-score configurations. Its forward mapping uses the hold-last-completed-window rule after availability; the first score is backfilled over warm-up. The crop sensitivity output contains 349 paired series after excluding the one series whose entire anomalous interval lies in the removed warm-up region. The corrected mapping unit-test report records 22/22 checks passing, including the future-score noninterference test for gaps.

The corrected full-series macro VUS-PR inflation range across window configurations is {full_infl.min():.1f}--{full_infl.max():.1f}%. Recomputing the same ratios from the common-valid-interval crop means gives {crop_infl.min():.1f}--{crop_infl.max():.1f}%. Compared on the same 349 paired series, warm-up cropping changes mapping inflation by {crop_delta.min():+.1f} to {crop_delta.max():+.1f} percentage points (see the CSV for detector-level values). The detector order is unchanged in the saved crop report (Spearman 1.0); the full benchmark forward-vs-retrospective rank correlation is 0.60.

The event summary reports 16,308 events and configuration-specific misses/delays. These are conditional summary statistics: delay means exclude missed events, and the event-pooled median is zero for every configuration. The current summary files do not preserve pointwise alarm-state histories needed to determine the fraction of events already in alarm before onset, first new alarm after onset, or the exact number of events crossing the threshold-calibration boundary.

## Interpretation and limits

- Warm-up exclusion changes forward VUS-PR by {out.loc[mask, 'crop_minus_full_forward'].abs().min():.3f}--{out.loc[mask, 'crop_minus_full_forward'].abs().max():.3f} on the common 349-series subset and does not erase the mapping difference. This supports robustness to that specific crop sensitivity.
- The existing result remains a causal score-assignment audit after availability, not a fully strict online evaluation of every point: the warm-up backfill has no contemporaneously available first score, and the event threshold is calibrated from an initial score prefix.
- The real-data initialization rule selects the prefix using anomaly labels. The corrected Section 4 benchmark does not include a corrected-protocol label-free initialization re-evaluation.
- Adaptive stride is selected using complete-series length to cap windows. This requires a known horizon in the current implementation; the outputs do not test an unknown-horizon deployment schedule.
- No new strict no-backfill VUS or event-level reanalysis is claimed: the local real-data cache contains `lat` and `starts` but no raw point labels or per-window score arrays, and `data/raw/` is empty. Recomputing such metrics would require an unavailable evidence input, not just a mapping formula.

## Reproducible files

- Detector-level mapping/crop table: `results/temporal_protocol_comparison.csv`
- Paired per-series mapping differences and bootstrap intervals: `results/temporal_paired_inference.csv`
- Event summary copied without modification: `results/event_summary_reused.csv`
- Sources: `refine-logs/section4_corrected/CORRECTED_BENCHMARK_RESULTS.csv`, `CORRECTED_PER_SERIES_RESULTS.csv`, `CORRECTED_EVENT_STATISTICS.csv`, `CORRECTED_WARMUP.csv`, `MAPPING_UNIT_TESTS.md`, `CORRECTION_REPORT.md`.
"""
    (REPORTS / "TEMPORAL_EVALUATION_REPORT.md").write_text(report, encoding="utf-8")


def adaptation_retention():
    src = ROOT / "refine-logs" / "r045_p1_drift_scale.csv"
    d = pd.read_csv(src)
    rows = []
    for (D, rep, policy), g in d.groupby(["D", "rep", "policy"]):
        pure = g[g.variant.eq("pure")].post_fpr.dropna().to_numpy(float)
        anom = g[g.variant.eq("anom")].tail_recall.dropna().to_numpy(float)
        if not len(pure) or not len(anom):
            continue
        rows.append({"drift_transition_points": int(D), "representation": rep,
                     "memory_policy": policy, "adaptation_mean_1_minus_post_fpr": float(1 - pure.mean()),
                     "adaptation_sd": float(pure.std(ddof=1)) if len(pure) > 1 else 0.0,
                     "adaptation_n": len(pure), "post_drift_fpr_mean": float(pure.mean()),
                     "retention_tail_recall_mean": float(anom.mean()),
                     "retention_sd": float(anom.std(ddof=1)) if len(anom) > 1 else 0.0,
                     "retention_n": len(anom),
                     "pairing": "configuration matched; independent seed sets across pure/anomaly variants",
                     "source": "refine-logs/r045_p1_drift_scale.csv"})
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS / "adaptation_retention_metrics.csv", index=False)

    tests = []
    raw_p = []
    for rep in sorted(d.rep.unique()):
        for metric, variant, col, direction in [
            ("adaptation", "pure", "post_fpr", "rolling minus static on 1-FPR"),
            ("retention", "anom", "tail_recall", "rolling minus static on tail recall"),
        ]:
            sub = d[(d.rep == rep) & (d.variant == variant)]
            wide = sub.pivot(index=["D", "seed"], columns="policy", values=col).dropna()
            if "static" not in wide or "rolling" not in wide:
                continue
            a = wide["rolling"] - wide["static"]
            if metric == "adaptation":
                a = -a
            res = stats.wilcoxon(a, zero_method="wilcox") if np.any(a != 0) else None
            p = float(res.pvalue) if res else 1.0
            ci = bootstrap_ci(a, seed=20261220 + len(tests))
            tests.append({"representation": rep, "outcome": metric, "variant": variant,
                          "n_matched_streams": len(a), "rolling_minus_static_mean": float(a.mean()),
                          "median_difference": float(a.median()), "bootstrap_95_ci_low": ci[0],
                          "bootstrap_95_ci_high": ci[1], "paired_wilcoxon_p_raw": p,
                          "difference_definition": direction,
                          "note": "pairing is within a stream across policies; anomaly and pure variants are not seed-paired"})
            raw_p.append(p)
    # Holm correction across this fixed family of four representation x outcome comparisons.
    order = np.argsort(raw_p)
    adjusted = np.empty(len(raw_p), float)
    running = 0.0
    m = len(raw_p)
    for rank, ix in enumerate(order):
        running = max(running, min(1.0, (m - rank) * raw_p[ix]))
        adjusted[ix] = running
    for row, p_adj in zip(tests, adjusted):
        row["paired_wilcoxon_p_holm"] = float(p_adj)
    pd.DataFrame(tests).to_csv(RESULTS / "adaptation_retention_paired_tests.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import t
    colors = {"static": "#0072B2", "rolling": "#D55E00"}
    markers = {0: "o", 128: "s", 512: "^", 1024: "D"}
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), sharex=True, sharey=True)
    for ax, rep in zip(axes, ["stats", "raw"]):
        q = summary[summary.representation.eq(rep)]
        for _, r in q.iterrows():
            n1, n2 = int(r.adaptation_n), int(r.retention_n)
            xerr = t.ppf(.975, n1 - 1) * r.adaptation_sd / np.sqrt(n1) if n1 > 1 else 0
            yerr = t.ppf(.975, n2 - 1) * r.retention_sd / np.sqrt(n2) if n2 > 1 else 0
            ax.errorbar(r.adaptation_mean_1_minus_post_fpr, r.retention_tail_recall_mean,
                        xerr=xerr, yerr=yerr, marker=markers[int(r.drift_transition_points)],
                        color=colors[r.memory_policy], markersize=5, capsize=2,
                        linestyle="none", alpha=.85)
            ax.annotate(str(int(r.drift_transition_points)),
                        (r.adaptation_mean_1_minus_post_fpr, r.retention_tail_recall_mean),
                        xytext=(3, 3), textcoords="offset points", fontsize=6)
        ax.set_title("Statistical features" if rep == "stats" else "Raw windows")
        ax.grid(True, linewidth=.4, alpha=.4)
        ax.set_xlim(-.05, 1.05); ax.set_ylim(-.05, 1.05)
    axes[0].set_ylabel("Retention: tail recall")
    for ax in axes: ax.set_xlabel("Adaptation: 1 − post-drift FPR")
    from matplotlib.lines import Line2D
    handles = [Line2D([0],[0],marker='o',color='w',markerfacecolor=colors[p],label=p.title(),markersize=6)
               for p in ["static","rolling"]]
    handles += [Line2D([0],[0],marker=markers[D],color='0.35',linestyle='none',label=f"D={D}",markersize=5)
                for D in [0,128,512,1024]]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(.5, -.02))
    fig.suptitle("Adaptation and retention under matched design conditions", y=1.01, fontsize=10)
    fig.tight_layout(rect=(0,.12,1,.97))
    fig.savefig(FIGS / "adaptation_retention_tradeoff.pdf", bbox_inches="tight")
    plt.close(fig)

    # Summarize the invalid/saturated calibration cell separately.
    raw = d[d.rep.eq("raw") & d.variant.eq("pure")].groupby("policy").post_fpr.agg(["mean","std","count"])
    stats_summ = d[d.rep.eq("stats")].groupby(["variant","policy"]).agg(
        post_fpr=("post_fpr","mean"), tail_recall=("tail_recall","mean"))
    (REPORTS / "ADAPTATION_RETENTION_REPORT.md").write_text(f"""# Adaptation--retention report

## Design and pairing

The analysis uses R045's synthetic spectral-drift suite ($D\\in\\{{0,128,512,1024\\}}$), paired configuration factors (representation, memory policy, drift length), and five generated streams per variant/cell. Benign-drift (`pure`) and persistent-anomaly (`anom`) variants use separate seed ranges, so the plotted adaptation and retention coordinates are matched by design cell but **not paired by seed across outcomes**. Static and rolling policies are paired within each individual stream. Adaptation is $1-\\mathrm{{FPR}}_{{post-drift}}$ on the pure variant; retention is the saved tail-window recall on the anomaly variant. The pure-variant post-drift interval begins after the scripted transition exclusion and contains only windows without anomaly labels.

## Results

For statistical features, mean post-drift FPR is {stats_summ.loc[('pure','static'),'post_fpr']:.3f} for static memory and {stats_summ.loc[('pure','rolling'),'post_fpr']:.3f} for rolling memory; on anomaly variants, mean tail recall is {stats_summ.loc[('anom','static'),'tail_recall']:.3f} and {stats_summ.loc[('anom','rolling'),'tail_recall']:.3f}, respectively. This suite therefore shows the expected adaptation/retention separation for this representation and synthetic signal family. Seed-level uncertainty and per-transition means are in `results/adaptation_retention_metrics.csv`; within-stream policy contrasts with Holm-adjusted paired tests are in `results/adaptation_retention_paired_tests.csv`.

Raw-window scores have a degenerate calibration pattern in this suite: benign-variant post-drift FPR is {raw.loc['static','mean']:.3f} for static and {raw.loc['rolling','mean']:.3f} for rolling, with the same score threshold reported for this configuration. The source analysis identifies near-zero prefix thresholds caused by half-period sampling. These raw points are retained in the figure for transparency, but they do not provide an informative adaptation comparison.

## Limits

This is a controlled synthetic design, not a real-stream adaptation estimate. The two outcome variants are not seed-matched. The threshold degeneracy makes raw-window results unsuitable as a substantive trade-off claim. R045 uses a fixed $C=32$, $s=32$, $W=512$, and its own recorded threshold calibration. It does not isolate a generic causal frontier, and no frontier curve is fitted. The persistence controller is not included in this specific A/R table because it has no matched pure/anomaly result in this suite. The result supports only the measured policy contrast under these conditions.

## Files

- Figure: `figures/adaptation_retention_tradeoff.pdf`
- Data: `results/adaptation_retention_metrics.csv`, `results/adaptation_retention_paired_tests.csv`
- Source: `refine-logs/r045_p1_drift_scale.csv`; implementation: `scripts/m4_r045_drift_scale.py`.
""", encoding="utf-8")


def memory_timescale():
    r043 = pd.read_csv(ROOT / "refine-logs" / "r043_p1_capacity.csv")
    r041 = pd.read_csv(ROOT / "refine-logs" / "r041_p1_timescale.csv")
    r044 = pd.read_csv(ROOT / "refine-logs" / "r044_p1_ws.csv")
    rows = []

    def model_row(suite, rep, predictor, x, y, n):
        mask = np.isfinite(x) & np.isfinite(y)
        xx, yy = np.asarray(x)[mask], np.asarray(y)[mask]
        if len(xx) < 3 or np.std(xx) == 0:
            return
        slope, intercept, r, p, se = stats.linregress(xx, yy)
        fit = intercept + slope * xx
        rows.append({"suite": suite, "representation": rep, "outcome": "segment_mean_contamination" if "pollution" in n else "tail_recall",
                     "predictor": predictor, "n_rows": len(xx), "pearson_r": r,
                     "spearman_rho": stats.spearmanr(xx, yy).statistic,
                     "linear_r2": 1 - np.sum((yy-fit)**2)/np.sum((yy-yy.mean())**2),
                     "slope": slope, "p_descriptive": p})

    a = r043[r043.policy.eq("rolling")].copy()
    for rep, g in a.groupby("rep"):
        y = g.pollution_seg.to_numpy(float)
        for name, x in {
            "log_rho_m": np.log(g.rho_m.to_numpy(float)),
            "log_L": np.log(g.L.to_numpy(float)),
            "log_anomalous_window_count_over_C": np.log(g.anom_windows.to_numpy(float) / g.C.to_numpy(float)),
        }.items():
            model_row("capacity confirmation (R043)", rep, name, x, y, "pollution")
    b = r041[(r041.policy.eq("rolling")) & (r041.L.ge(8))]
    for rep, g in b.groupby("rep"):
        y = g.pollution_seg.to_numpy(float)
        for name, x in {"log_rho_m": np.log(g.rho_m.to_numpy(float)),
                        "log_L": np.log(g.L.to_numpy(float))}.items():
            model_row("heterogeneous initial suite (R041 v2 + v4b; L>=8)", rep, name, x, y, "pollution")
    # R044 is a raw-window-only sweep; it has no representation column.
    c = r044[r044.policy.eq("rolling")]
    for name, x in {"log_rho_m": np.log(c.rho_m.to_numpy(float)),
                    "log_rho_w": np.log(c.rho_w.to_numpy(float)),
                    "log_L": np.log(c.L.to_numpy(float))}.items():
        model_row("windowing sweep raw tail recall (R044)", "raw", name, x,
                  c.tail_recall.to_numpy(float), "tail")

    # Exact ideal-FIFO prediction for pre-update contamination over contiguous any-hit event windows.
    fifo = a.copy()
    fifo["theoretical_fifo_mean_prewrite_contamination"] = [
        float(np.mean(np.minimum(np.arange(int(n)) / int(cap), 1.0)))
        for n, cap in zip(fifo.anom_windows, fifo.C)
    ]
    fifo["observed_minus_theoretical"] = fifo.pollution_seg - fifo.theoretical_fifo_mean_prewrite_contamination
    fifo.to_csv(RESULTS / "fifo_theoretical_validation.csv", index=False)
    pd.DataFrame(rows).to_csv(RESULTS / "replacement_predictors.csv", index=False)
    report = """# Memory time-scale report

## Recomputed matched-predictor comparisons

Every predictor comparison uses the same row subset within each suite/representation; see `results/replacement_predictors.csv` for $n$, Pearson/Spearman association, and simple linear $R^2$. The R043 rolling-write rows support an association between normalized replacement scale and segment-mean contamination in the confirmation design. R044's raw tail-recall sweep instead tests different outcomes and finds that the score consequence is not organized by the same scale as consistently. These are observational row-level diagnostics with repeated configurations from shared streams; row counts are not independent stream counts, and the displayed p-values are descriptive only.

## Exact FIFO reference check

`results/fifo_theoretical_validation.csv` compares each saved R043 rolling cell with the exact discrete mean of pre-update FIFO contamination, $n^{-1}\\sum_{j=0}^{n-1}\\min(j/C,1)$, using the recorded any-hit anomalous-window count $n$ and capacity $C$. Under the code's unconditional one-write-per-window policy and contiguous anomaly-overlapping windows, this is the exact memory-composition reference after the first anomalous write, provided memory is full and initially clean. It is not a fitted model. Any deviation is retained cell by cell rather than removed. The relation to point duration remains approximate because window length and any-hit overlap determine $n$.

## Causal state replay audit

`results/memory_replay/causal_capacity_respecting_R041_replay.csv` replays the cached R041 features from the first window after prefill, with a full capacity-limited memory and score-before-write updates. Across the combined v2 and v4b rows, segment-mean post-update contamination has linear $R^2=0.156$ against $\\log\\rho_m$ and $R^2=0.025$ against $\\log L$ (995 rows per representation). These differ from the historical pre/post-state and row selection used for the archived $0.256/0.016$ summaries. R041's saved tail recalls are reproduced, but contamination is not: the historical implementation replays prefill windows through the evaluated update loop. Therefore the $0.256$ value should be treated as an archived statistic, not as the result of this causal reanalysis.

For R043, the historical implementation did not cap initialization memory at $C$ for $C=8$ and used 16 references in the static arm. A new cached-feature replay holds the original 16-window calibration fixed while enforcing capacity-respecting memory initialization and FIFO updates. It retains $R^2=0.833$ against $\\log\\rho_m$ and $R^2=0.158$ against $\\log L$ per representation (400 repeated configuration rows; 80 streams). This supports an association in that confirmation design, not an independently fitted mechanism model. Capacity-sensitive detection outcomes from the old R043 C=8 cells require this corrected state protocol before use.

Nominal $Cs=4096$ versus effective span 2464, beta-gated contamination 0.027--0.046 at observed write rates 0.288--0.299 for the applicable larger-capacity cells, and the $C=8$ beta cell (contamination 0.482, write rate 0.672) are recorded in `refine-logs/r041_p1_timescale_analysis.md`; that cell differs in both capacity and realized write rate. Representation-dependent score outcomes in R044 remain separate from contamination replay. None of these results establish a universal detector-failure boundary.

## Sources

`refine-logs/r041_p1_timescale.csv`, `r043_p1_capacity.csv`, `r044_p1_ws.csv`, and the corresponding analysis notes; deterministic recomputation code: `scripts/summarize_evidence.py`.
"""
    (REPORTS / "MEMORY_TIMESCALE_REPORT.md").write_text(report, encoding="utf-8")


def verification_report():
    a = pd.read_csv(RESULTS / "verification_audit" / "schedule_controlled_ablation.csv")
    summ = pd.read_csv(RESULTS / "verification_audit" / "schedule_controlled_summary.csv")
    comp_rows = []
    raw_ps = []
    for B in sorted(a.budget_w.unique()):
        sub = a[a.budget_w.eq(B)].pivot(index="file", columns="mode",
            values=["actual_queries","total_writes","erroneous_write_rate","memory_contamination_time_mean","tail_recall"])
        for outcome in ["actual_queries", "total_writes", "erroneous_write_rate", "memory_contamination_time_mean", "tail_recall"]:
            comparisons = [("original_short_circuit", "no_propagation"),
                           ("schedule_controlled", "no_propagation")]
            if outcome == "erroneous_write_rate":
                comparisons.append(("schedule_controlled", "original_short_circuit"))
            for arm, control in comparisons:
                x = sub[(outcome, arm)].to_numpy(float)
                y = sub[(outcome, control)].to_numpy(float)
                valid = np.isfinite(x) & np.isfinite(y)
                diff = x[valid] - y[valid]
                if outcome == "erroneous_write_rate":
                    dv = diff
                    test = stats.wilcoxon(dv) if len(dv) and np.any(dv != 0) else None
                    p = float(test.pvalue) if test else 1.0
                    raw_ps.append(p)
                else:
                    p = np.nan
                comp_rows.append({"budget_w":B,"comparison":f"{arm} minus {control}",
                                  "outcome":outcome,"n_streams":int(valid.sum()),
                                  "mean_difference":float(np.mean(diff)) if len(diff) else np.nan,
                                  "paired_wilcoxon_p":p if outcome=="erroneous_write_rate" else np.nan})
    comp_df = pd.DataFrame(comp_rows)
    test_mask = comp_df.outcome.eq("erroneous_write_rate")
    raw = comp_df.loc[test_mask, "paired_wilcoxon_p"].to_numpy(float)
    order = np.argsort(raw)
    adjusted = np.empty_like(raw)
    running = 0.0
    m = len(raw)
    for rank, ix in enumerate(order):
        running = max(running, min(1.0, (m - rank) * raw[ix]))
        adjusted[ix] = running
    comp_df["paired_wilcoxon_p_holm_9_tests"] = np.nan
    comp_df.loc[test_mask, "paired_wilcoxon_p_holm_9_tests"] = adjusted
    comp_df.to_csv(RESULTS / "verification_audit" / "paired_comparisons.csv", index=False)
    # Exactness checks against the relevant historical no-VPR R030/R031 arms.
    hist_prop = pd.read_csv(ROOT / "refine-logs" / "r031_p1_propagate.csv")
    hist_prop = hist_prop[(hist_prop.strategy.eq("periodic_prop")) &
                          (hist_prop.tau.eq(0.9)) & (hist_prop.prop_len.eq(16))]
    orig = a[a["mode"].eq("original_short_circuit")].merge(
        hist_prop[["file","budget_w","err_write","r_tail","n_verify"]],
        on=["file","budget_w"], suffixes=("_reconstructed","_historical"), validate="one_to_one")
    orig["err_write_abs_diff"] = (orig.erroneous_write_rate - orig.err_write).abs()
    orig["tail_recall_abs_diff"] = (orig.tail_recall - orig.r_tail).abs()
    orig["query_count_abs_diff"] = (orig.actual_queries - orig.n_verify).abs()
    hist_base = pd.read_csv(ROOT / "refine-logs" / "r030v3_p1_verify.csv")
    hist_base = hist_base[(hist_base.strategy.eq("periodic"))]
    base = a[a["mode"].eq("no_propagation")].merge(
        hist_base[["file","budget_w","err_write","r_tail","n_verify"]],
        on=["file","budget_w"], suffixes=("_reconstructed","_historical"), validate="one_to_one")
    base["err_write_abs_diff"] = (base.erroneous_write_rate - base.err_write).abs()
    base["tail_recall_abs_diff"] = (base.tail_recall - base.r_tail).abs()
    base["query_count_abs_diff"] = (base.actual_queries - base.n_verify).abs()
    pd.concat([orig.assign(check_arm="R031 periodic_prop"), base.assign(check_arm="R030 periodic")],
              ignore_index=True).to_csv(RESULTS / "verification_audit" / "reconstruction_check.csv", index=False)
    replay_err_max = float(orig.err_write_abs_diff.max())
    replay_tail_max = float(orig.tail_recall_abs_diff.max())
    replay_queries_max = int(orig.query_count_abs_diff.max())
    base_err_max = float(base.err_write_abs_diff.max())
    base_tail_max = float(base.tail_recall_abs_diff.max())
    base_queries_max = int(base.query_count_abs_diff.max())
    report = f"""# Verification scheduling and confounding report

## Code-path finding

The evaluated propagation implementation checks for a match before staging the current candidate. On a match, it executes `continue`, skipping candidate staging, a scheduled query if this is a query window, and any buffer flush at that window. The behavior is visible in `scripts/m4_r037_budget_use.py` (R037) and is described in the manuscript algorithm. It means nominal $B$ does not guarantee identical realized queries or buffer processing across no-propagation and propagation arms.

## Deterministic replay and controlled ablation

The ten existing v4b streams and cached pooled latent representations were replayed on CPU, without encoder inference. The replay uses the R031 cosine $k$-NN scorer, eight-window prefill, median-based write gate, $\\tau=0.9$, $P=16$, newest-candidate selection, and the original query-triggered flush behavior. The `original_short_circuit` arm reproduces historical R031 periodic propagation with maximum absolute differences: ERR {replay_err_max:.3g}, tail recall {replay_tail_max:.3g}, query count {replay_queries_max}. The no-propagation arm likewise matches R030 periodic with maximum differences ERR {base_err_max:.3g}, tail recall {base_tail_max:.3g}, query count {base_queries_max}. This validates the replay implementation against the corresponding saved results.

The schedule-controlled arm stages the same candidates as the no-propagation arm and preserves the same query windows and newest-candidate selections. At each scheduled flush, only unqueried candidates matched by an active propagation reference are blocked; verified candidates receive their answer normally. This isolates admission blocking while holding query and flush counts fixed, though the memory-dependent beta gate can still change downstream admission decisions as memory evolves.

| B | Arm | Mean actual queries | Mean writes | Mean erroneous-write rate | Mean time-averaged contamination | Mean tail recall |
|---:|---|---:|---:|---:|---:|---:|
""" + "\n".join(
        f"| {int(r.budget_w)} | {r['mode']} | {r.queries_mean:.1f} | {r.writes_mean:.1f} | {r.err_write_mean:.3f} | {r.contamination_mean:.3f} | {r.tail_recall_mean:.3f} |"
        for _, r in summ.iterrows()) + f"""

At $B=4,8,16$, the original short-circuit arm averages 13.0, 9.0, and 5.5 actual queries, compared with 27.0, 14.0, and 7.0 without propagation. Thus the historical ERR improvements are confounded with fewer queries/flushes and fewer total writes. In the schedule-controlled replay, queried windows match the no-propagation arm within each stream and budget. Total writes nevertheless fall because matched candidates are blocked and the memory-dependent gate changes. Mean ERR is {summ[summ['mode'].eq('schedule_controlled')].err_write_mean.mean():.3f} in the controlled cells, while tail recall remains {summ[summ['mode'].eq('schedule_controlled')].tail_recall_mean.mean():.3f}; some normal candidates are also blocked. Across nine paired ERR comparisons, Holm-adjusted $p=0.018$ for the eight contrasts with raw $p=0.00195$, and $p=0.063$ for the schedule-controlled versus original arm at $B=16$. This supports an admission/composition effect, not an established detection gain.

## Query-budget interpretation

The historical R031/R037 results must not be described as matched realized query budgets. Their nominal intervals are matched, but propagation changes the actual query and flush counts. The schedule-controlled result is a newly computed deterministic replay on the same ten cached v4b streams; it should be reported separately from the historical experiments. The verifier is simulated from ground-truth window labels, not human feedback. Writes use the same window-level any-hit label to calculate ERR, with unverified admissions handled by the beta rule. An ERR with zero admitted writes is undefined.

## Files and source

- `results/verification_audit/schedule_controlled_ablation.csv`
- `results/verification_audit/schedule_controlled_summary.csv`
- `results/verification_audit/paired_comparisons.csv`
- `results/verification_audit/reconstruction_check.csv`
- Source code: `scripts/schedule_controlled_ablation.py`; historical implementation: `scripts/m4_r037_budget_use.py`.
- Historical comparison: `refine-logs/r030v3_p1_verify.csv`, `r031_p1_propagate.csv`; the separate R037 VPR arm is not used as the reproduction target because it additionally purifies memory.
"""
    (REPORTS / "VERIFICATION_CONFOUNDING_REPORT.md").write_text(report, encoding="utf-8")


def experiment_inventory():
    rows = [
        ["R027 Position", "Position-dependent event diagnostics", "synthetic v1/v2 caches", "window KNN; 768-point prefill; mixed mapping saved", "r027_p0_v3.csv", "VUS-PR, whole-segment recall, window delay, FPR", "Yes", "Do not rename whole-segment recall as tail recall; mapping varies by output"],
        ["R032 Position/controller", "controller and position suite", "synthetic + TSB-350", "controller scorer/policy combinations", "r032_p0_controller_v3.csv; TSB NPZ shards", "VUS-PR and switching diagnostics", "Partial", "Scorer and memory policy co-vary; TSB label-free result predates corrected mapping"],
        ["R040 Prevalence controlled", "event duration/count at matched mass", "synthetic v5", "raw/stat features; static/rolling; W512 s32 C32 k5; symmetric and forward mappings", "r040_p1_decouple.csv", "VUS, tail recall, event detect, null permutation", "Yes", "20 score permutations; no MOMENT inference in this suite"],
        ["R041 Time-scale", "memory contamination and time scale", "synthetic v2/v4b + cached MOMENT/raw", "rolling/beta; C grid; recorded mapping as in analysis", "r041_p1_timescale.csv", "contamination, tail recall, span, write rate, survival", "Yes", "absorption ratio unstable at near-zero heads; legacy replay scores include prefill chronology"],
        ["R042 + corrected Section 4", "TSB benchmark temporal audit", "350-series score result cache; raw labels unavailable locally", "six window configurations + two point baselines", "section4_corrected/*.csv,jsonl,md", "macro VUS, crop sensitivity, event misses/delays", "Partial", "No per-window scores/raw labels for new strict no-backfill or pre-alarm event reconstruction"],
        ["R043 Capacity confirmation", "capacity condition confirmation", "synthetic v6", "raw/stats; static/rolling; W512 s32; 20 seeds", "r043_p1_capacity.csv", "tail recall, memory contamination, VUS", "Yes", "Pre-registered capacity-side recall criterion failed; reports differing threshold issues"],
        ["R044 Window/stride", "window overlap and replacement sensitivity", "v2/v4b caches", "window/stride/capacity sweep", "r044_p1_ws.csv", "tail recall, VUS, scale ratios", "Yes", "raw tail recall not monotonically organized by rho_m"],
        ["R045 Drift-scale", "benign drift adaptation vs anomaly retention", "synthetic v7", "pure/anom variants; raw/stats; static/rolling; C32", "r045_p1_drift_scale.csv", "post-drift FPR, tail recall, recovery, VUS", "Yes", "Pure/anomaly variants use disjoint seeds; raw thresholds saturate at near zero"],
        ["R030/R031/R033/R037/R047 verification", "query selection, propagation, purification and budget", "synthetic v4b + pooled latents", "simulated labels; B grids; propagation/P and VPR variants", "r030/r031/r033/r037/r047 csv/logs", "ERR, tail recall, contamination, query counts", "Yes", "Propagation short-circuits staging/query/flush; schedule-controlled replay added here"],
    ]
    pd.DataFrame(rows, columns=["Experiment","Scientific purpose","Data","Configuration","Cached artifacts","Available metrics","Reusable","Known issues"]).to_csv(RESULTS / "experiment_inventory.csv", index=False)
    lines = ["# Experiment inventory", "", "The inventory below records reusable evidence located in the current workspace. Paths are relative to the workspace root. The table is generated from the initial repository scan and the author-maintained experiment notes; it does not assume that experiment identifiers alone define protocol details.", "", "| Experiment | Scientific purpose | Data | Configuration | Cached artifacts | Available metrics | Reusable | Known issues |", "|---|---|---|---|---|---|---|---|"]
    for row in rows:
        lines.append("| " + " | ".join(str(x).replace("|", "\\|") for x in row) + " |")
    lines += ["", "## Resource inventory", "", "- Python 3.13.3; NumPy 2.3.5; pandas 2.3.3; SciPy 1.16.2; Matplotlib 3.10.7; statsmodels 0.14.5.", "- PyTorch 2.9.0+cpu; CUDA unavailable; no encoder/model inference was run.", "- LaTeX tools found: latexmk, XeLaTeX, pdfLaTeX, BibTeX.", "- No active Python/LaTeX process was visible with `Get-Process`; WMI process and volume enumeration returned access denied.", "- The workspace root is not a Git repository; no Git status could be recorded. A read-only nested third-party TSB-AD repository exists.", "- Current manuscript/PDF snapshot is stored under `backup/`.", "", "## Data availability check", "", "- `data/tsbadu_latents/`: 350 NPZ files, sampled file keys `lat`, `starts`; no point labels or score arrays.", "- `data/raw/`: empty.", "- `data/synthetic/v2`, `v4b`, `v6`, `v7` and corresponding caches exist and support deterministic CPU replays.", "- `refine-logs/section4_corrected/`: corrected full benchmark, per-series outcomes, event summary, warm-up crop, and mapping test reports exist."]
    (OVN / "EXPERIMENT_INVENTORY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    temporal_audit()
    adaptation_retention()
    memory_timescale()
    verification_report()
    experiment_inventory()
    print("Evidence summaries written under", OVN)


if __name__ == "__main__":
    main()
