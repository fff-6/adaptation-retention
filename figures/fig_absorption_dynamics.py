"""Figure 4 (memory contamination without detection loss): within-event
dynamics for the documented case (settle drift, 512-point anomaly, seed 48).

Data: exp2_adaptation_retention/results/anomaly_absorption_trajectory.npz (signal),
trajectory_window_metrics.csv (per-window scores and contamination),
trajectory_case_selection.csv (documented case-selection rule and boundaries).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "exp2_adaptation_retention" / "results"
OUT = ROOT / "figures" / "fig_absorption_dynamics.pdf"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                     "axes.labelsize": 9.5, "axes.titlesize": 9.5,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                     "legend.fontsize": 8, "pdf.fonttype": 42,
                     "ps.fonttype": 42})

case = pd.read_csv(RES / "trajectory_case_selection.csv").iloc[0]
m = pd.read_csv(RES / "trajectory_window_metrics.csv")
m = m[m.case.eq("median_absorption")]
d = np.load(RES / "anomaly_absorption_trajectory.npz")
signal = d["median_absorption_signal"]
threshold = float(case.threshold)
beta = float(case.beta)
drift_onset = int(case.drift_onset)
intervals = [tuple(int(v) for v in s.split(":")) for s in str(case.anomaly_labeled_intervals).split(";")]

POL = {"static": ("Static memory", "#3f72a5", "o", "-"),
       "rolling": ("Rolling memory (FIFO)", "#c8494d", "s", "-"),
       "beta": ("Beta-gated memory", "#368d4a", "^", "-")}

fig, axes = plt.subplots(1, 3, figsize=(8.6, 2.75))
fig.subplots_adjust(left=.065, right=.995, bottom=.20, top=.80, wspace=.34)

ax = axes[0]
t = np.arange(len(signal))
ax.plot(t, signal, color="#30343b", lw=.7)
for lo, hi in intervals:
    ax.axvspan(lo, hi + 1, color="#c8494d", alpha=.14, lw=0)
ax.axvline(drift_onset, color="#368d4a", ls=(0, (3, 3)), lw=1)
ax.text(drift_onset + 30, ax.get_ylim()[1], "drift onset", fontsize=8,
        color="#368d4a", va="top")
ax.set_title("(a) Signal and anomalies", loc="left", fontweight="bold")
ax.set_xlabel("Time (points)")
ax.set_ylabel("Observed value")

for k, ax in zip(["scores", "contam"], [axes[1], axes[2]]):
    for lo, hi in intervals:
        ax.axvspan(lo, hi + 1, color="#c8494d", alpha=.12, lw=0)

ax = axes[1]
for pol, (label, color, marker, ls) in POL.items():
    sub = m[m.memory_policy.eq(pol)].sort_values("window_index")
    assert (sub.score_available_at == sub.window_end_inclusive + 1).all()
    ax.plot(sub.score_available_at, sub.window_score, ls, color=color, lw=1.2,
            marker=marker, ms=2.6, mec="none", label=label)
ax.axhline(threshold, color="#30343b", ls="--", lw=1,
           label="Detection threshold")
ax.set_yscale("log")
ax.set_title("(b) Window scores", loc="left", fontweight="bold")
ax.set_xlabel("Time (points)")
ax.set_ylabel("k-NN score (log scale)")

ax = axes[2]
for pol, (label, color, marker, ls) in POL.items():
    if pol == "static":
        continue
    sub = m[m.memory_policy.eq(pol)].sort_values("window_index")
    ax.plot(sub.score_available_at, sub.memory_contamination_pre_update, ls,
            color=color, lw=1.2, marker=marker, ms=2.4, mec="none", label=label)
ax.set_ylim(-0.04, 1.08)
ax.set_title("(c) Pre-update contamination", loc="left", fontweight="bold")
ax.set_xlabel("Time (points)")
ax.set_ylabel("Anomalous fraction of memory")

for ax in axes:
    ax.set_xlim(0, len(signal))
    ax.grid(alpha=.22, linewidth=.55)
    ax.spines[["top", "right"]].set_visible(False)
h, l = axes[1].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", bbox_to_anchor=(.52, .995),
           ncol=4, frameon=False, handlelength=1.8, columnspacing=1.0,
           labelspacing=.45)
fig.savefig(OUT, bbox_inches="tight", pad_inches=.035)
print(f"saved {OUT}")
