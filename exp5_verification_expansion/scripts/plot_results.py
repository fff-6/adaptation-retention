"""Generate figures directly from the complete paired result tables."""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1]
FIG = EXP / "FIGURES"
DATA = EXP / "FIGURE_DATA"
FIG.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)
COLORS = {"mean_shift": "#0072B2", "variance_scale": "#D55E00", "frequency_shift": "#009E73"}
ARM = {"B": "#0072B2", "C": "#D55E00"}


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def overview(pairs):
    p = pairs[(pairs.experiment == "main") & (pairs.B == 8)]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.7))
    for ax, metric, label in ((axes[0], "pre_update_contamination_time_mean", "Pre-update contamination"),
                              (axes[1], "event_internal_tail", "Event-internal tail recall")):
        for shape, group in p.groupby("anomaly_shape"):
            ax.scatter(group[f"B_{metric}"], group[f"C_{metric}"], s=9, alpha=.45,
                       color=COLORS[shape], label=shape)
        lo = min(p[f"B_{metric}"].min(), p[f"C_{metric}"].min())
        hi = max(p[f"B_{metric}"].max(), p[f"C_{metric}"].max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=.8)
        ax.set_xlabel(f"B: {label}")
        ax.set_ylabel(f"C: {label}")
        ax.grid(alpha=.2)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, "fig1_contamination_and_tail_paired")


def delta_distribution(pairs):
    p = pairs[(pairs.experiment == "main") & (pairs.B == 8)]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.5))
    bins = np.linspace(-1, 1, 41)
    for shape, group in p.groupby("anomaly_shape"):
        axes[0].hist(group.delta_event_internal_tail, bins=bins, alpha=.45, label=shape,
                     color=COLORS[shape], density=True)
    axes[0].axvline(0, color="black", ls="--", lw=.8)
    axes[0].set_xlabel("Δ event-internal tail recall (C−B)")
    axes[0].set_ylabel("Density")
    axes[0].legend(frameon=False, fontsize=7)
    for shape, group in p.groupby("anomaly_shape"):
        axes[1].scatter(group.delta_pre_update_contamination_time_mean,
                        group.delta_event_internal_tail, s=10, alpha=.45,
                        color=COLORS[shape], label=shape)
    axes[1].axhline(0, color="black", ls="--", lw=.8)
    axes[1].axvline(0, color="black", ls="--", lw=.8)
    axes[1].set_xlabel("Δ pre-update contamination")
    axes[1].set_ylabel("Δ event-internal tail recall")
    axes[1].grid(alpha=.2)
    fig.tight_layout()
    save(fig, "fig2_delta_tail_and_contamination")


def heterogeneity(summary):
    s = summary[(summary.metric == "event_internal_tail") &
                summary.analysis_level.str.startswith("heterogeneity_") &
                (summary.analysis_level != "heterogeneity_cell")]
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.4))
    for ax, factor in zip(axes.flat, ("anomaly_shape", "strength", "duration", "background")):
        sub = s[s.analysis_level == f"heterogeneity_{factor}"]
        y = np.arange(len(sub))
        ax.barh(y, sub.mean_delta, xerr=[sub.mean_delta - sub.ci95_low, sub.ci95_high - sub.mean_delta],
                color="#0072B2", alpha=.8, capsize=3)
        ax.set_yticks(y, sub.group)
        ax.axvline(0, color="black", ls="--", lw=.8)
        ax.set_title(factor)
        ax.set_xlabel("Δ event-internal tail, mean [95% CI]")
        ax.grid(axis="x", alpha=.2)
    fig.tight_layout()
    save(fig, "fig3_condition_heterogeneity")
    s.to_csv(DATA / "heterogeneity_tail_summary.csv", index=False)


def tradeoff(pairs):
    p = pairs[pairs.experiment == "main"]
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.3))
    grouped = p.groupby("B").agg(queries=("actual_queries", "mean"),
                                 blocked_anom=("C_blocked_anomalous_candidates", "mean"),
                                 blocked_normal=("C_blocked_normal_candidates", "mean"),
                                 delta_tail=("delta_event_internal_tail", "mean"),
                                 delta_normal_fpr=("delta_normal_forward_point_fpr", "mean")).reset_index()
    axes[0].plot(grouped.B, grouped.queries, marker="o", label="Actual queries", color="#0072B2")
    axes[0].plot(grouped.B, grouped.blocked_anom, marker="o", label="Blocked anomalies", color="#D55E00")
    axes[0].plot(grouped.B, grouped.blocked_normal, marker="o", label="Blocked normals", color="#009E73")
    axes[0].set_xticks([4, 8, 16])
    axes[0].set_ylabel("Mean count per stream")
    axes[0].set_xlabel("Query interval B")
    axes[0].legend(frameon=False, fontsize=7)
    axes[1].bar(grouped.B.astype(str), grouped.delta_tail, color="#0072B2")
    axes[1].axhline(0, color="black", lw=.8)
    axes[1].set_ylabel("Δ event-internal tail")
    axes[1].set_xlabel("Query interval B")
    axes[2].bar(grouped.B.astype(str), grouped.delta_normal_fpr, color="#009E73")
    axes[2].axhline(0, color="black", lw=.8)
    axes[2].set_ylabel("Δ forward normal-point FPR")
    axes[2].set_xlabel("Query interval B")
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    save(fig, "fig4_query_protection_adaptation_tradeoff")
    grouped.to_csv(DATA / "query_tradeoff_by_B.csv", index=False)


def robustness(summary):
    s = summary[(summary.analysis_level == "robustness_config") &
                (summary.metric == "event_internal_tail")].sort_values("mean_delta")
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    y = np.arange(len(s))
    ax.barh(y, s.mean_delta, xerr=[s.mean_delta - s.ci95_low, s.ci95_high - s.mean_delta],
            color="#6A51A3", alpha=.85, capsize=3)
    ax.set_yticks(y, s.group)
    ax.axvline(0, color="black", ls="--", lw=.8)
    ax.set_xlabel("Δ event-internal tail recall (C−B), mean [95% CI]")
    ax.grid(axis="x", alpha=.2)
    fig.tight_layout()
    save(fig, "fig5_robustness_configurations")


def select_cases(pairs):
    p = pairs[(pairs.experiment == "main") & (pairs.B == 8)]
    improvement = p.loc[p.delta_event_internal_tail.idxmax()]
    unchanged = p[p.delta_event_internal_tail == 0]
    unchanged = unchanged.loc[unchanged.delta_margin_internal_tail_mean.abs().idxmax()]
    if (p.delta_event_internal_tail < 0).any():
        decline = p.loc[p.delta_event_internal_tail.idxmin()]
        decline_reason = "largest_tail_decline"
    else:
        drift = p[p.background != "none"]
        decline = drift.loc[drift.delta_post_shift_forward_point_fpr.idxmax()]
        decline_reason = "largest_post_shift_fpr_increase_no_tail_decline"
    cases = []
    for kind, row, reason in (("improvement", improvement, "largest_tail_improvement"),
                              ("unchanged", unchanged, "zero_tail_change_largest_absolute_margin_change"),
                              ("decline_or_adaptation_cost", decline, decline_reason)):
        cases.append({"case": kind, "stream_id": row.stream_id, "config_id": row.config_id, "B": 8,
                      "selection_rule": reason, "delta_tail": row.delta_event_internal_tail,
                      "delta_margin": row.delta_margin_internal_tail_mean,
                      "delta_post_shift_fpr": row.delta_post_shift_forward_point_fpr})
    out = pd.DataFrame(cases)
    out.to_csv(EXP / "REPRESENTATIVE_CASES.csv", index=False)
    return out


def representative(pairs):
    cases = select_cases(pairs)
    fig, axes = plt.subplots(3, 2, figsize=(11, 8))
    source = []
    for i, case in cases.iterrows():
        sid, config = case.stream_id, case.config_id
        with np.load(EXP / "data" / "streams" / f"{sid}.npz", allow_pickle=False) as s:
            labels = s["anomaly_label"]
        a = int(np.flatnonzero(labels)[0]); b = int(np.flatnonzero(labels)[-1]) + 1
        traces = {}
        for arm, prefix in (("B_verification_no_propagation", "B"), ("C_matched_query_propagation", "C")):
            path = EXP / "trajectories" / "main" / config / f"{sid}_B8_{arm}.npz"
            with np.load(path, allow_pickle=False) as d:
                traces[prefix] = pd.DataFrame(d["windows"])
                if prefix == "C":
                    decisions = pd.DataFrame(d["decisions"])
        for prefix in ("B", "C"):
            w = traces[prefix]
            axes[i, 0].plot(w.score_available_at, w.raw_score, color=ARM[prefix], lw=1, label=prefix)
            axes[i, 1].plot(w.score_available_at, w.pre_update_contamination, color=ARM[prefix], lw=1, label=prefix)
            w = w.assign(case=case["case"], stream_id=sid, arm=prefix)
            source.append(w)
        threshold = traces["B"].threshold.iloc[0]
        axes[i, 0].axhline(threshold, color="black", ls="--", lw=.7)
        for ax in axes[i]:
            ax.axvspan(a, b, color="#DDCC77", alpha=.13)
            ax.grid(alpha=.2)
        axes[i, 0].set_title(f"{case['case']}: {sid}", fontsize=8)
        axes[i, 0].set_ylabel("Score")
        axes[i, 1].set_ylabel("Pre-update contamination")
        if len(decisions):
            blocked = decisions[decisions.decision == "propagation_block"]
            if len(blocked):
                axes[i, 1].scatter(blocked.window, np.zeros(len(blocked)), marker="x", s=12,
                                   color="black", label="Propagation block")
        axes[i, 0].legend(frameon=False, fontsize=7)
    axes[-1, 0].set_xlabel("Score availability time")
    axes[-1, 1].set_xlabel("Score availability time")
    fig.tight_layout()
    save(fig, "fig6_representative_window_mechanisms")
    pd.concat(source, ignore_index=True).to_csv(DATA / "representative_case_windows.csv", index=False)


def main():
    pairs = pd.read_csv(EXP / "PAIRED_COMPARISON.csv")
    summary = pd.read_csv(EXP / "STATISTICAL_SUMMARY.csv")
    overview(pairs)
    delta_distribution(pairs)
    heterogeneity(summary)
    tradeoff(pairs)
    robustness(summary)
    representative(pairs)
    pairs.to_csv(DATA / "all_paired_comparison.csv", index=False)
    print("generated 6 figures (PDF and PNG) with source data")


if __name__ == "__main__":
    main()
