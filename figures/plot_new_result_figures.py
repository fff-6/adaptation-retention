from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT
OUT = ROOT / "figures"
FIGSIZE_WIDTH = 390.0 / 72.0

FORWARD = "#4477AA"
RETROSPECTIVE = "#EE7733"
MATCHED = "#228833"
CONNECTOR = "#B8BDC5"
TEXT = "#30343B"
GRID = "#D9DDE1"

LABELS = {
    "static_knn": "Static KNN",
    "frozen_anchor": "Frozen anchor",
    "memstream_beta": "MemStream beta gate",
    "rolling_knn": "Rolling KNN",
    "raw_static_knn": "Raw-window static KNN",
    "raw_rolling_knn": "Raw-window rolling KNN",
}
EXPECTED_TEMPORAL = {
    "static_knn": (0.2045, 0.3736, 82.7),
    "frozen_anchor": (0.1955, 0.3460, 76.9),
    "memstream_beta": (0.2064, 0.3624, 75.6),
    "rolling_knn": (0.2112, 0.3081, 45.9),
    "raw_static_knn": (0.1353, 0.2103, 55.4),
    "raw_rolling_knn": (0.1190, 0.1914, 60.9),
}
EXPECTED_CONTAMINATION = {
    (4, "no_propagation"): 0.354,
    (4, "schedule_controlled"): 0.000,
    (8, "no_propagation"): 0.371,
    (8, "schedule_controlled"): 0.000,
    (16, "no_propagation"): 0.367,
    (16, "schedule_controlled"): 0.000,
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.edgecolor": TEXT,
    "text.color": TEXT,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
})


def style_axis(ax, grid_axis):
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6, alpha=0.65, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(0.8)
    ax.tick_params(length=3, width=0.7, pad=3)


def save_all(fig, stem):
    paths = []
    for extension in ("pdf", "svg", "png"):
        path = OUT / f"{stem}.{extension}"
        kwargs = {"dpi": 900} if extension == "png" else {}
        fig.savefig(path, format=extension, facecolor="white", **kwargs)
        paths.append(path)
    return paths


def load_temporal_data():
    path = REPO / "exp1_temporal_consistency" / "results" / "mapping_macro_summary.csv"
    raw = pd.read_csv(path)
    full = raw[(raw.protocol == "benchmark_full") & raw.mapping.isin(["A", "D"])].copy()
    assert set(full.config) == set(LABELS)
    assert len(full) == 12 and (full.n == 350).all()
    assert np.isfinite(full[["mean", "ci95_low", "ci95_high"]].to_numpy()).all()

    wide = full.pivot(index="config", columns="mapping", values="mean")
    wide["change"] = (wide.D / wide.A - 1.0) * 100.0
    ranks = full.pivot(index="config", columns="mapping", values="rank")
    wide["rank_forward"] = ranks.A
    wide["rank_retrospective"] = ranks.D
    for config, (forward, retrospective, change) in EXPECTED_TEMPORAL.items():
        row = wide.loc[config]
        assert round(row.A, 4) == forward
        assert round(row.D, 4) == retrospective
        assert round(row.change, 1) == change
    assert wide.rank_forward.idxmin() == "rolling_knn"
    assert wide.rank_retrospective.idxmin() == "static_knn"
    assert (wide.D > wide.A).all()

    shared = pd.read_csv(REPO / "results" / "shared" / "temporal_protocol_comparison.csv")
    shared = shared[shared.detector.isin(LABELS)].set_index("detector")
    for config, row in wide.iterrows():
        assert np.isclose(row.A, shared.loc[config].corrected_forward_mean, atol=1e-6)
        assert np.isclose(row.D, shared.loc[config].corrected_retrospective_mean, atol=1e-6)
    return wide.sort_values("A", ascending=True), path


def load_verification_data():
    path = REPO / "exp3_verification" / "results" / "verification_audit" / "schedule_controlled_ablation.csv"
    raw = pd.read_csv(path)
    modes = ["no_propagation", "schedule_controlled"]
    raw = raw[raw["mode"].isin(modes) & raw.budget_w.isin([4, 8, 16])].copy()
    assert len(set(raw.file)) == 10
    for budget in (4, 8, 16):
        subset = raw[raw.budget_w == budget]
        arms = {mode: subset[subset["mode"] == mode] for mode in modes}
        assert all(arms[mode].file.nunique() == 10 for mode in modes)
        assert set(arms[modes[0]].file) == set(arms[modes[1]].file)
        paired = arms[modes[0]][["file", "query_candidate_indices"]].merge(
            arms[modes[1]][["file", "query_candidate_indices"]],
            on="file", suffixes=("_no", "_matched"), validate="one_to_one",
        )
        assert paired.query_candidate_indices_no.equals(paired.query_candidate_indices_matched)

    means = raw.groupby(["budget_w", "mode"], as_index=False).agg(
        n_streams=("file", "nunique"),
        contamination=("memory_contamination_time_mean", "mean"),
        tail_recall=("tail_recall", "mean"),
    )
    for (budget, mode), expected in EXPECTED_CONTAMINATION.items():
        row = means[(means.budget_w == budget) & (means["mode"] == mode)].iloc[0]
        assert row.n_streams == 10
        assert round(row.contamination, 3) == expected
        assert np.isclose(row.tail_recall, 0.5)

    summary_path = REPO / "exp3_verification" / "results" / "verification_audit" / "schedule_controlled_summary.csv"
    summary = pd.read_csv(summary_path)
    summary = summary[summary["mode"].isin(modes)].set_index(["budget_w", "mode"])
    for _, row in means.iterrows():
        saved = summary.loc[(row.budget_w, row["mode"])]
        assert np.isclose(row.contamination, saved.contamination_mean)
        assert np.isclose(row.tail_recall, saved.tail_recall_mean)
    return means, raw, path


def plot_temporal(data):
    fig, ax = plt.subplots(figsize=(FIGSIZE_WIDTH, 3.25))
    fig.subplots_adjust(left=0.295, right=0.865, bottom=0.245, top=0.965)
    y = np.arange(len(data))
    for position, (config, row) in zip(y, data.iterrows()):
        ax.plot([row.A, row.D], [position, position], color=CONNECTOR,
                linewidth=2.0, solid_capstyle="round", zorder=1)
        ax.scatter(row.A, position, s=42, marker="o", color=FORWARD,
                   edgecolor="white", linewidth=0.65, zorder=3)
        ax.scatter(row.D, position, s=42, marker="s", color=RETROSPECTIVE,
                   edgecolor="white", linewidth=0.65, zorder=3)
        ax.text(0.408, position, f"+{row.change:.1f}%", ha="left", va="center",
                fontsize=8, color=TEXT)

    forward_leader = data.index.get_loc("rolling_knn")
    retrospective_leader = data.index.get_loc("static_knn")
    ax.text(data.loc["rolling_knn", "A"], forward_leader + 0.28, "Rank 1",
            ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=FORWARD)
    ax.text(data.loc["static_knn", "D"], retrospective_leader + 0.28, "Rank 1",
            ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=RETROSPECTIVE)

    ax.set_yticks(y)
    ax.set_yticklabels([LABELS[config] for config in data.index])
    ax.set_ylim(-0.55, len(data) - 0.25)
    ax.set_xlim(0.0, 0.46)
    ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax.set_xticklabels(["0.0", "0.1", "0.2", "0.3", "0.4"])
    ax.set_xlabel("Macro-average VUS-PR", labelpad=3)
    ax.tick_params(axis="y", length=0)
    style_axis(ax, "x")

    handles = [
        Line2D([0], [0], color="none", marker="o", markersize=6,
               markerfacecolor=FORWARD, markeredgecolor="white", label="Forward"),
        Line2D([0], [0], color="none", marker="s", markersize=6,
               markerfacecolor=RETROSPECTIVE, markeredgecolor="white", label="Retrospective"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.015),
               ncol=2, frameon=False, handletextpad=0.55, columnspacing=1.8)
    return save_all(fig, "fig_temporal_score_assignment")


def plot_verification(data, streams):
    fig, axes = plt.subplots(1, 2, figsize=(FIGSIZE_WIDTH, 2.65))
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.285, top=0.875, wspace=0.34)
    modes = [
        ("no_propagation", "No propagation", FORWARD),
        ("schedule_controlled", "Matched-query propagation", MATCHED),
    ]
    budgets = [4, 8, 16]
    x = np.arange(len(budgets))
    width = 0.34

    for ax, metric, title, ylabel in [
        (axes[0], "contamination", "(a) Memory contamination", "Mean memory contamination"),
        (axes[1], "tail_recall", "(b) Tail recall", "Mean tail recall"),
    ]:
        for index, (mode, _, color) in enumerate(modes):
            values = []
            stream_groups = []
            for budget in budgets:
                selected = (data.budget_w == budget) & (data["mode"] == mode)
                row = data[selected].iloc[0]
                values.append(float(row[metric]))
                stream_groups.append(
                    streams[(streams.budget_w == budget) & (streams["mode"] == mode)].sort_values("file")
                )
            positions = x + (index - 0.5) * width
            bars = ax.bar(positions, values, width=width, color=color, alpha=0.32,
                          edgecolor=color, linewidth=0.75, zorder=2)
            stream_metric = "memory_contamination_time_mean" if metric == "contamination" else "tail_recall"
            for position, value, group in zip(positions, values, stream_groups):
                offsets = np.linspace(-0.32 * width, 0.32 * width, len(group))
                ax.scatter(position + offsets, group[stream_metric], s=5.5, color=color,
                           alpha=0.78, edgecolors="none", zorder=4)
            for position, value in zip(positions, values):
                if value == 0:
                    ax.plot([position - width / 2, position + width / 2], [0, 0],
                            color=color, linewidth=2.2, zorder=3)
                decimals = 2 if metric == "tail_recall" else 3
                ax.text(position, value + 0.025, f"{value:.{decimals}f}", ha="center",
                        va="bottom", fontsize=7.4, color=TEXT)

        ax.set_title(title, loc="left", fontweight="bold", pad=5)
        ax.set_xticks(x)
        ax.set_xticklabels([str(budget) for budget in budgets])
        ax.set_xlabel("Query interval $B$ (windows)", labelpad=3)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0.0, 1.0)
        ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlim(-0.6, len(budgets) - 0.4)
        style_axis(ax, "y")

    handles = [Patch(facecolor=color, alpha=0.32, edgecolor=color, label=label)
               for _, label, color in modes]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.52, 0.018),
               ncol=2, frameon=False, handlelength=1.4, handletextpad=0.55,
               columnspacing=1.3)
    return save_all(fig, "fig_memory_integrity_decoupling")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    temporal, temporal_path = load_temporal_data()
    verification, verification_streams, verification_path = load_verification_data()
    outputs = plot_temporal(temporal) + plot_verification(verification, verification_streams)
    print("Temporal source:", temporal_path)
    print(temporal[["A", "D", "change", "rank_forward", "rank_retrospective"]].to_string(
        float_format=lambda value: f"{value:.10f}"
    ))
    print("Verification source:", verification_path)
    print(verification.to_string(index=False, float_format=lambda value: f"{value:.10f}"))
    for path in outputs:
        print("Saved:", path)


if __name__ == "__main__":
    main()
