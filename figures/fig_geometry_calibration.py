"""Supplementary: representation geometry vs calibrated threshold under shared
contamination (earlier manuscript version; current manuscript reports Table 3).

Data: legacy/results/e02_geometry.csv (per-stream means; the same experiments
summarized in Table 3 of the main text).
Panels: (a) prolonged-anomaly comparison (contamination ~0.971),
(b) multi-duration comparison (contamination ~0.654).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "legacy" / "results" / "e02_geometry.csv"
OUT = ROOT / "figures" / "fig_geometry_calibration.pdf"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                     "axes.labelsize": 9.5, "axes.titlesize": 9.5,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                     "legend.fontsize": 8.5, "pdf.fonttype": 42,
                     "ps.fonttype": 42})

df = pd.read_csv(DATA)
STYLE = {"moment": ("MOMENT latents", "#3f72a5", "o"),
         "raw": ("Raw windows", "#c8494d", "s"),
         "stats": ("Statistical features", "#368d4a", "^")}
TITLES = {"v4b": "(a) Prolonged-anomaly comparison ($\\bar{q}=0.971$)",
          "v6": "(b) Multi-duration comparison ($\\bar{q}=0.654$)"}
# per-panel annotation offsets (points) for the per-representation mean labels
OFFSETS = {"v4b": {"moment": (14, 16), "raw": (12, -4), "stats": (-12, 10)},
           "v6": {"raw": (9, 8), "stats": (-10, 9)}}
FIGSIZE = {"v4b": 9, "v6": 9}
MEANSIZE = {"v4b": 9, "v6": 10}

fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3))
fig.subplots_adjust(left=.09, right=.99, bottom=.17, top=.83, wspace=.30)

for ax, (suite, sub) in zip(axes, df.groupby("suite")):
    for rep, s in sub.groupby("rep"):
        label, color, marker = STYLE[rep]
        ax.plot(s.knn_dist_mean, s.threshold, marker, color=color, ms=3.6,
                mec="none", alpha=.55, label=label, zorder=2)
        mean = s.groupby("rep").agg({"knn_dist_mean": "mean", "threshold": "mean",
                                     "tail_recall": "mean"}).iloc[0]
        ax.plot(mean.knn_dist_mean, mean.threshold, marker, color=color,
                ms=MEANSIZE[suite], mec="black", mew=.7, alpha=.95, zorder=3)
        ax.annotate(f"recall={mean.tail_recall:.2f}",
                    xy=(mean.knn_dist_mean, mean.threshold),
                    xytext=OFFSETS[suite][rep], textcoords="offset points",
                    fontsize=8, color=color)
    lim = (1e-4, 4)
    ax.plot(lim, lim, "--", color="#30343b", lw=.9, zorder=1,
            label="Distance = threshold" if ax is axes[0] else None)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Mean tail-window $k$-NN distance")
    ax.set_ylabel("Calibrated threshold")
    ax.set_title(TITLES[suite], loc="left", fontweight="bold")
    ax.grid(alpha=.22, linewidth=.55, which="major")
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(.03, .97, "scores below\nthreshold\n(undetected)", transform=ax.transAxes,
            fontsize=7.5, va="top", ha="left", color="#555555")
    ax.text(.97, .03, "scores above\nthreshold", transform=ax.transAxes,
            fontsize=7.5, va="bottom", ha="right", color="#555555")

from matplotlib.lines import Line2D
handles = [Line2D([], [], marker=m, color=c, ls="", ms=6.5, mec="black",
                  mew=.5, label=lab) for rep, (lab, c, m) in STYLE.items()]
handles.append(Line2D([], [], color="#30343b", ls="--", lw=.9,
                      label="Distance = threshold"))
fig.legend(handles, [h.get_label() for h in handles],
           loc="upper center", bbox_to_anchor=(.52, .995), ncol=4,
           frameon=False, handlelength=1.6, columnspacing=1.0, labelspacing=.45)
fig.savefig(OUT, bbox_inches="tight", pad_inches=.035)
print(f"saved {OUT}")
