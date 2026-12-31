"""Figure 3 (memory contamination dynamics): capacity-respecting cached-feature
replays (no encoder inference)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import LogLocator, NullFormatter

ROOT = Path(__file__).resolve().parents[1]
OVN = ROOT / "exp2_adaptation_retention"
DATA = OVN / "results" / "memory_replay"
OUT = ROOT / "figures" / "fig3_memory_dynamics.pdf"

COLORS = {"moment": "#3f72a5", "raw": "#c8494d", "stats": "#368d4a"}
LABELS = {"moment": "MOMENT latents", "raw": "Raw windows", "stats": "Statistical features"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                     "axes.labelsize": 9.5, "axes.titlesize": 9.5,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                     "legend.fontsize": 8.5, "pdf.fonttype": 42,
                     "ps.fonttype": 42, "svg.fonttype": "none"})

r41 = pd.read_csv(DATA / "causal_capacity_respecting_R041_replay.csv")
r43 = pd.read_csv(DATA / "causal_capacity_respecting_R043_replay_fixed_original_calibration.csv")
frames = [r41[r41.policy.eq("rolling")], r43[r43.policy.eq("rolling")]]
df = pd.concat(frames, ignore_index=True)
bins = np.logspace(-2, 2, 12)
fig, axes = plt.subplots(1, 3, figsize=(8.2, 4.0))
fig.subplots_adjust(left=.085, right=.99, bottom=.18, top=.68, wspace=.50)

suite_markers = {"R041": "o", "R043": "s"}
legend_handles = {}
for (suite, rep), subset in df.groupby(["suite", "representation"]):
    color = COLORS.get(rep, "#555555")
    marker = suite_markers["R043" if suite.startswith("R043") else "R041"]
    suite_label = "Memory capacity analysis" if suite.startswith("R043") else "Anomaly duration and drift /\nprolonged anomalies"
    label = f"{suite_label}: {LABELS.get(rep, rep)}"
    for ax, metric in zip(axes[:2], ["segment_mean_contamination_post", "tail_recall"]):
        ax.scatter(subset.rho_m, subset[metric], marker=marker, s=7, alpha=.16,
                   color=color, edgecolors="none")
        binned = subset.assign(bin=pd.cut(subset.rho_m, bins)).groupby("bin", observed=True)
        xmean = binned.rho_m.mean()
        line, = ax.plot(xmean, binned[metric].mean(), marker + "-", color=color,
                        label=label, lw=1.5, ms=3.5, zorder=3)
        if metric == "tail_recall":
            legend_handles[label] = line

axes[0].set_title("(a) Segment-mean\ncontamination", loc="left", fontweight="bold")
axes[1].set_title("(b) Tail recall", loc="left", fontweight="bold")
axes[2].set_title("(c) Effective memory span", loc="left", fontweight="bold")
for ax in axes[:2]:
    ax.set_xscale("log"); ax.set_xlim(.008, 12); ax.set_ylim(-.03, 1.04)
    ax.set_xlabel(r"Normalized duration $\rho_m=L/(C s)$", labelpad=2)
    ax.set_xticks([.01, .1, 1, 10]); ax.set_xticklabels([r"$10^{-2}$", r"$10^{-1}$", "$1$", "$10$"])
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * .1))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(alpha=.22, linewidth=.6, which="major")
axes[0].set_ylabel("Segment-mean contamination")
axes[1].set_ylabel("Tail recall")
axes[0].set_yticks([0, .5, 1]); axes[1].set_yticks([0, .5, 1])
axes[0].axvline(1, color="#30343b", ls="--", lw=.9)
axes[1].axvline(1, color="#30343b", ls="--", lw=.9, label=r"Nominal $\rho_m=1$")

for rep, subset in r41[r41.policy.eq("rolling")].groupby("representation"):
    span = subset.groupby("C").effective_span_at_event_end_points.mean()
    axes[2].plot(span.index * 32, span.values, "o-", color=COLORS.get(rep, "#555555"),
                 label=LABELS.get(rep, rep), lw=1.45, ms=3.1)
axes[2].plot([256, 4096], [256, 4096], "--", color="#30343b", lw=.9,
             label="Equality reference")
axes[2].set_xscale("log"); axes[2].set_yscale("log")
axes[2].xaxis.set_major_locator(LogLocator(base=10, numticks=5))
axes[2].yaxis.set_major_locator(LogLocator(base=10, numticks=5))
axes[2].set_xlabel("Nominal replacement scale $C s$\n(points)")
axes[2].set_ylabel("Measured span (points)")
axes[2].grid(alpha=.22, linewidth=.55, which="both")

h, labels = axes[1].get_legend_handles_labels()
threshold = [(line, label) for line, label in zip(h, labels) if label == r"Nominal $\rho_m=1$"]
ordered = [(handle, label) for label, handle in legend_handles.items()] + threshold
fig.legend([x[0] for x in ordered], [x[1] for x in ordered],
           loc="upper center", bbox_to_anchor=(.52, .995), ncol=2,
           frameon=False, handlelength=1.8, columnspacing=1.15,
           labelspacing=.5)
fig.savefig(OUT, bbox_inches="tight", pad_inches=.035)
print(f"saved {OUT}")
