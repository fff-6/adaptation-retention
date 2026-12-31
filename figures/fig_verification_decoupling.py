"""Supplementary paired per-stream comparison: memory protection vs sustained
detectability under matched-query verification replay (Table 4 experiments;
figure rendered for earlier manuscript versions).

Data: exp3_verification/results/verification_audit/schedule_controlled_ablation.csv
(ten cached streams per query interval; modes no_propagation vs schedule_controlled).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "exp3_verification" / "results" / "verification_audit" / "schedule_controlled_ablation.csv"
OUT = ROOT / "figures" / "fig_verification_decoupling.pdf"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                     "axes.labelsize": 9.5, "axes.titlesize": 9.5,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                     "legend.fontsize": 8.5, "pdf.fonttype": 42,
                     "ps.fonttype": 42})

df = pd.read_csv(DATA)
MODES = [("no_propagation", "No propagation"), ("schedule_controlled", "Matched-query replay")]
BUDGETS = [4, 8, 16]
METRICS = [("memory_contamination_time_mean", "Mean memory contamination"),
           ("tail_recall", "Tail recall")]

fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0))
fig.subplots_adjust(left=.085, right=.99, bottom=.19, top=.82, wspace=.30)

for ax, (metric, ylabel) in zip(axes, METRICS):
    xticks, xlabels = [], []
    for bi, B in enumerate(BUDGETS):
        base = bi * 2.6
        for k, (mode, _) in enumerate(MODES):
            sub = df[(df.budget_w.eq(B)) & (df["mode"].eq(mode))]
            pos = base + k
            xticks.append(pos)
            xlabels.append(f"B={B}\n{mode.replace('no_propagation', 'no prop.').replace('schedule_controlled', 'matched')}")
            if metric == "memory_contamination_time_mean":
                color = "#c8494d" if mode == "no_propagation" else "#3f72a5"
                vals = sub[metric].values
                ax.plot([pos] * len(vals), vals, "_", color=color, ms=9,
                        alpha=.5, zorder=2)
                ax.plot(pos, vals.mean(), "o", color=color, ms=6,
                        mec="black", mew=.6, zorder=3)
            else:
                vals = sub[metric].values
                ax.plot([pos] * len(vals), vals, "_", color="#555555", ms=9,
                        alpha=.45, zorder=2)
        # paired lines between the two modes of this budget
        wide = df[df.budget_w.eq(B)].pivot(index="file", columns="mode",
                                           values=metric)
        for _, row in wide.iterrows():
            ax.plot([base, base + 1], [row["no_propagation"],
                                       row["schedule_controlled"]],
                    color="#8a8f98", lw=.8, alpha=.65, zorder=1)
        means = [df[(df.budget_w.eq(B)) & (df["mode"].eq(mode))][metric].mean()
                 for mode, _ in MODES]
        ax.plot([base, base + 1], means, "o-", color="#30343b", lw=2.0,
                ms=5, mec="white", mew=.5, zorder=4, label="Mean" if bi == 0 else None)
    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels, fontsize=7.2)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=.22, linewidth=.55)
    ax.spines[["top", "right"]].set_visible(False)

axes[0].set_title("(a) Memory contamination", loc="left", fontweight="bold")
axes[1].set_title("(b) Tail recall (later half of event)", loc="left",
                  fontweight="bold")
axes[0].set_ylim(-0.05, 0.62)
axes[1].set_ylim(0.1, 0.9)
axes[0].legend(frameon=False, loc="upper right")
fig.savefig(OUT, bbox_inches="tight", pad_inches=.035)
print(f"saved {OUT}")
