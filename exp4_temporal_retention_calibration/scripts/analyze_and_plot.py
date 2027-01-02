"""Create analysis tables, plot-source data, and manuscript-independent figures."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1]
FIG = OUT / "figures"
DATA = FIG / "source_data"
FIG.mkdir(exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)
COLORS = {"static": "#0072B2", "rolling": "#D55E00", "beta": "#009E73",
          "no_propagation": "#0072B2", "schedule_controlled": "#D55E00"}
METRIC_LABELS = {"window_overlap_tail": "Window-overlap", "event_internal_tail": "Event-internal",
                 "forward_point_tail": "Forward point"}


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", dpi=240)
    plt.close(fig)


def temporal_tables() -> dict:
    comparison = pd.read_csv(OUT / "RETENTION_METRIC_COMPARISON.csv")
    eligibility = pd.read_csv(OUT / "EVENT_ELIGIBILITY_REPORT.csv")
    tails = comparison[comparison.metric.isin(METRIC_LABELS)]
    specs = {
        "ADAPTATION_STRICT_SUMMARY.csv": ("Section 5.1 synthetic adaptation-retention", ["representation", "policy"]),
        "TABLE3_STRICT_SUMMARY.csv": ("Section 5.5 representation geometry", ["cohort", "representation"]),
        "THRESHOLD_STRICT_SUMMARY.csv": ("Section 5.5 fixed-trajectory calibration", ["calibration"]),
        "VERIFICATION_STRICT_SUMMARY.csv": ("Section 6.3 historical verification", ["duration", "cohort", "policy"]),
        "FIGURE4_STRICT_SUMMARY.csv": ("Section 5.4 contamination counterexample", ["policy"]),
    }
    for filename, (study, groups) in specs.items():
        sub = tails[tails.study == study]
        wide = sub.pivot_table(index=groups + ["series", "event_id"], columns="metric", values="value").reset_index()
        summary = wide.groupby(groups, dropna=False)[list(METRIC_LABELS)].agg(["count", "mean"])
        summary.columns = [f"{metric}_{agg}" for metric, agg in summary.columns]
        summary.reset_index().to_csv(OUT / filename, index=False)
    post = eligibility.groupby(["study", "source_item", "cohort"], dropna=False).agg(
        n_events=("series", "size"), mean_tail_post_fraction=("tail_score_post_event_fraction", "mean"),
        total_tail_windows=("n_overlap_tail", "sum"), post_tail_windows=("n_tail_score_post_event", "sum"),
        mean_forward_coverage=("forward_point_coverage", "mean"), min_forward_coverage=("forward_point_coverage", "min"),
        incomplete_forward_events=("forward_point_coverage", lambda x: int((x < 1).sum()))).reset_index()
    post["pooled_tail_post_fraction"] = post.post_tail_windows / post.total_tail_windows
    post.to_csv(OUT / "TEMPORAL_POST_EVENT_AUDIT.csv", index=False)
    for filename in ("REALDATA_FPR_COMPARISON.csv", "SYNTHETIC_FPR_COMPARISON.csv"):
        df = pd.read_csv(OUT / filename)
        groups = ["policy"] if filename.startswith("REAL") else ["variant", "representation", "policy"]
        summary = df.groupby(groups).agg(n_series_or_streams=("window_fpr", "size"),
                                        n_window_evaluable=("window_fpr", "count"),
                                        window_fpr=("window_fpr", "mean"),
                                        n_forward_evaluable=("forward_point_fpr", "count"),
                                        forward_point_fpr=("forward_point_fpr", "mean")).reset_index()
        summary.to_csv(OUT / filename.replace("COMPARISON", "SUMMARY"), index=False)
    real = pd.read_csv(OUT / "REALDATA_STRICT_SUMMARY.csv")
    selected = real[(real.cohort == "selected_69") & (real.duration == "all")].copy()
    return {"comparison": comparison, "eligibility": eligibility, "real": real, "selected_real": selected}


def paired_bootstrap(small: np.ndarray, large: np.ndarray, seed: int = 20261229) -> tuple:
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(small), (20000, len(small)))
    diff = np.asarray(small) - np.asarray(large)
    boot = diff[draws].mean(axis=1)
    return float(diff.mean()), float(np.quantile(boot, .025)), float(np.quantile(boot, .975))


def calibration_tables() -> pd.DataFrame:
    results = pd.read_csv(OUT / "CALIBRATION_EXPERIMENT_RESULTS.csv")
    rows = []
    comparisons = []
    fixed = results[(results.experiment_family == "fixed_original_k_reference") & (results.k == 5)]
    comparisons.append(("fixed_original", fixed, 8, 16))
    prospective = results[(~results.fixed_original_trajectory) & (results.k == 5) & (results.stride == 32)]
    for background, group in prospective.groupby("background"):
        comparisons.append((f"strict_{background}", group, 8, 16))
        comparisons.append((f"strict_{background}", group, 16, 32))
    for name, group, small_r, large_r in comparisons:
        small = group[group.reference_size == small_r].set_index("seed").sort_index()
        large = group[group.reference_size == large_r].set_index("seed").sort_index()
        assert small.index.equals(large.index) and len(small) == 20
        for metric in ("threshold", "calibration_distance_mean", "original_tail_recall",
                       "event_internal_tail_recall", "forward_point_tail_recall", "normal_window_fpr",
                       "normal_forward_point_fpr", "tail_margin_mean"):
            delta, low, high = paired_bootstrap(small[metric].to_numpy(), large[metric].to_numpy())
            rows.append({"contrast": name, "small_reference": small_r, "large_reference": large_r,
                         "metric": metric, "mean_small": small[metric].mean(), "mean_large": large[metric].mean(),
                         "small_minus_large": delta, "paired_bootstrap95_low": low, "paired_bootstrap95_high": high})
    paired = pd.DataFrame(rows)
    paired.to_csv(OUT / "CALIBRATION_KEY_COMPARISONS.csv", index=False)
    return results


def plot_real(real: pd.DataFrame) -> None:
    selected = real[(real.cohort == "selected_69")]
    all_group = selected[selected.duration == "all"].set_index("metric")
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3))
    x = np.arange(3)
    for i, policy in enumerate(("static", "rolling")):
        values = [all_group.loc[m, f"{policy}_mean"] for m in METRIC_LABELS]
        axes[0].bar(x + (i - .5) * .34, values, width=.34, color=COLORS[policy], label=policy.title())
    axes[0].set_xticks(x, [METRIC_LABELS[m] for m in METRIC_LABELS])
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Mean tail recall (69 events)")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=.25)
    for metric, style in zip(METRIC_LABELS, ("-", "--", ":")):
        for policy in ("static", "rolling"):
            sub = selected[selected.metric == metric].set_index("duration").loc[["512-1023", ">=1024"]]
            axes[1].plot([0, 1], sub[f"{policy}_mean"], marker="o", linestyle=style,
                         color=COLORS[policy], label=f"{policy}, {METRIC_LABELS[metric]}")
    axes[1].set_xticks([0, 1], ["512–1023", "≥1024"])
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Mean tail recall")
    axes[1].set_xlabel("Event duration (points)")
    axes[1].grid(alpha=.25)
    axes[1].legend(frameon=False, fontsize=6, ncol=2)
    fig.tight_layout()
    save(fig, "fig_real_retention_strict_comparison")
    selected.to_csv(DATA / "real_retention_selected69.csv", index=False)


def plot_verification() -> None:
    df = pd.read_csv(OUT / "VERIFICATION_STRICT_SUMMARY.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2), sharey=True)
    for ax, duration in zip(axes, (1024, 2048)):
        sub = df[df.duration == duration]
        x = np.arange(3)
        for i, policy in enumerate(("no_propagation", "schedule_controlled")):
            p = sub[sub.policy == policy]
            vals = [p[f"{m}_mean"].mean() for m in METRIC_LABELS]
            ax.bar(x + (i - .5) * .34, vals, width=.34, color=COLORS[policy],
                   label="No propagation" if policy == "no_propagation" else "Matched-query propagation")
        ax.set_xticks(x, [METRIC_LABELS[m] for m in METRIC_LABELS])
        ax.set_title(f"L={duration}")
        ax.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("Mean tail recall")
    axes[0].set_ylim(0, .8)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, "fig_verification_strict_comparison")
    df.to_csv(DATA / "verification_strict.csv", index=False)


def plot_figure4() -> None:
    df = pd.read_csv(OUT / "FIGURE4_WINDOW_AUDIT.csv")
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.0), sharex=True)
    for policy in ("static", "rolling", "beta"):
        axes[0].plot(df.score_available_at, df[f"{policy}_score"], marker="o", ms=3,
                     color=COLORS[policy], label=policy.title())
        axes[1].plot(df.score_available_at, df[f"{policy}_contamination_pre"], marker="o", ms=3,
                     color=COLORS[policy], label=policy.title())
    axes[0].axhline(df.threshold.iloc[0], color="black", ls="--", lw=.8, label="Threshold")
    for ax in axes:
        ax.axvline(1636, color="black", ls=":", lw=1, label="Event end")
        ax.axvspan(1124, 1636, color="#DDCC77", alpha=.12)
        ax.grid(alpha=.25)
    axes[0].set_ylabel("Score at availability")
    axes[1].set_ylabel("Pre-update contamination")
    axes[1].set_xlabel("Point index")
    axes[0].legend(frameon=False, ncol=4, fontsize=7)
    fig.tight_layout()
    save(fig, "fig_figure4_temporal_contamination_audit")
    df.to_csv(DATA / "figure4_window_audit.csv", index=False)


def plot_calibration(results: pd.DataFrame) -> None:
    summary = pd.read_csv(OUT / "CALIBRATION_EXPERIMENT_SUMMARY.csv")
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.6))
    fixed = summary[summary.experiment_family == "fixed_original_k_reference"]
    for r, color in ((8, "#D55E00"), (16, "#0072B2")):
        sub = fixed[fixed.reference_size == r].sort_values("k")
        axes[0, 0].plot(sub.k, sub.threshold_mean, marker="o", color=color, label=f"R={r}")
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_xticks([1, 3, 4, 5, 7])
    axes[0, 0].set_xlabel("k")
    axes[0, 0].set_ylabel("Mean threshold (log scale)")
    axes[0, 0].set_title("Fixed original trajectory")
    axes[0, 0].legend(frameon=False)
    strict = summary[(~summary.experiment_family.str.startswith("fixed")) & (summary.stride == 32) & (summary.k == 5)]
    backgrounds = ["original_periodic", "mixed_periodic", "nonperiodic_ar1"]
    x = np.arange(3)
    for i, background in enumerate(backgrounds):
        sub = strict[strict.background == background].set_index("reference_size").loc[[8, 16, 32]]
        axes[0, 1].plot([8, 16, 32], sub.threshold_mean, marker="o", label=background)
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_xticks([8, 16, 32])
    axes[0, 1].set_xlabel("Reference size R")
    axes[0, 1].set_ylabel("Mean threshold (log scale)")
    axes[0, 1].set_title("Temporally separated calibration")
    axes[0, 1].legend(frameon=False, fontsize=7)
    stride = summary[summary.experiment_family.str.contains("strict_stride") & (summary.k == 5) & (summary.reference_size == 8)]
    for background in backgrounds:
        sub = stride[stride.background == background].groupby("stride").threshold_mean.mean().sort_index()
        axes[1, 0].plot(sub.index, sub.values, marker="o", label=background)
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_xticks([16, 24, 32, 64])
    axes[1, 0].set_xlabel("Stride s (R=8, k=5)")
    axes[1, 0].set_ylabel("Mean threshold (log scale)")
    axes[1, 0].set_title("Stride–background interaction")
    for background in backgrounds:
        sub = strict[strict.background == background].set_index("reference_size").loc[[8, 16, 32]]
        axes[1, 1].plot([8, 16, 32], sub.internal_tail_mean, marker="o", label=background)
    axes[1, 1].set_xticks([8, 16, 32])
    axes[1, 1].set_ylim(0, 1.05)
    axes[1, 1].set_xlabel("Reference size R")
    axes[1, 1].set_ylabel("Event-internal tail recall")
    axes[1, 1].set_title("Strict retention under prospective calibration")
    for ax in axes.flat:
        ax.grid(alpha=.25)
    fig.tight_layout()
    save(fig, "fig_calibration_mechanism_controls")
    summary.to_csv(DATA / "calibration_experiment_summary.csv", index=False)
    paired = pd.read_csv(OUT / "CALIBRATION_KEY_COMPARISONS.csv")
    paired.to_csv(DATA / "calibration_key_comparisons.csv", index=False)


def summary_json(temporal: dict, calibration: pd.DataFrame) -> None:
    selected = temporal["selected_real"]
    eligibility = temporal["eligibility"]
    comparison = temporal["comparison"]
    fixed = calibration[(calibration.experiment_family == "fixed_original_k_reference") & (calibration.k == 5)]
    strict = calibration[(~calibration.fixed_original_trajectory) & (calibration.k == 5) & (calibration.stride == 32)]
    summary = {
        "real_selected_69": selected.to_dict("records"),
        "eligibility": {
            "events": int(len(eligibility)),
            "events_with_any_unevaluable_metric": int(sum(any(row[f"{m}_status"] != "evaluable" for m in
                ("window_overlap_head", "window_overlap_tail", "event_internal_head", "event_internal_tail",
                 "forward_point_head", "forward_point_tail")) for _, row in eligibility.iterrows())),
            "min_forward_point_coverage": float(eligibility.forward_point_coverage.min()),
        },
        "fixed_original_k5": fixed.groupby("reference_size")[["threshold", "original_tail_recall", "event_internal_tail_recall",
                                                               "forward_point_tail_recall", "normal_window_fpr", "tail_margin_mean"]].mean().to_dict("index"),
        "strict_reference_size": strict.groupby(["background", "reference_size"])[["threshold", "event_internal_tail_recall"]].mean().reset_index().to_dict("records"),
        "reproduction": {
            "real_max_absolute_recall_error": float(pd.read_csv(OUT / "REALDATA_REPRODUCTION_CHECK.csv").difference.abs().max()),
            "table3_max_absolute_recall_error": float((pd.read_csv(OUT / "TABLE3_REPRODUCTION_CHECK.csv").tail_recall_reported -
                                                        pd.read_csv(OUT / "TABLE3_REPRODUCTION_CHECK.csv").tail_recall_recomputed).abs().max()),
            "verification_max_absolute_error": float(pd.read_csv(OUT / "VERIFICATION_REPRODUCTION_CHECK.csv").difference.abs().max()),
            "calibration_max_threshold_error": float(pd.read_csv(OUT / "CALIBRATION_ORIGINAL_REPRODUCTION_CHECK.csv").threshold_difference.abs().max()),
        },
    }
    def convert(obj):
        if isinstance(obj, tuple):
            return "|".join(map(str, obj))
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        raise TypeError(type(obj))
    (OUT / "ANALYSIS_SUMMARY.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=convert), encoding="utf-8")


def main() -> None:
    temporal = temporal_tables()
    calibration = calibration_tables()
    plot_real(temporal["real"])
    plot_verification()
    plot_figure4()
    plot_calibration(calibration)
    summary_json(temporal, calibration)
    print("analysis tables, source data, and figures saved", flush=True)


if __name__ == "__main__":
    main()
