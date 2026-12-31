"""Figure 2 (real-world persistence analysis): sustained-anomaly detection on
real TSB-AD-U series (static vs rolling memory), conditioned on initial
detection under rolling memory."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import json

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "exp2_adaptation_retention" / "results" / "realdata_tailrecall"
FIG = ROOT / "figures"

ev = pd.read_csv(RES / "realdata_tailrecall_events.csv")
det = ev[ev.rolling_head_recall > 0.5].copy()
cluster = {r["group"]: r for r in json.loads(
    (ROOT / "exp2_adaptation_retention" / "results" / "cluster_bootstrap.json").read_text())}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "pdf.fonttype": 42, "ps.fonttype": 42})

fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))

# (a) paired per-event tail recall, rolling vs static
ax = axes[0]
ax.scatter(det.static_tail_recall, det.rolling_tail_recall,
           s=22, alpha=0.65, facecolor="tab:blue", edgecolor="none")
lim = [-0.03, 1.03]
ax.plot(lim, lim, ls="--", lw=1, color="0.4")
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Static-memory tail recall")
ax.set_ylabel("Rolling-memory tail recall")
n_below = int((det.rolling_tail_recall < det.static_tail_recall).sum())
ax.set_title("(a) Paired retained events", fontsize=10, loc="left", fontweight="bold")
ax.text(.04, .96, f"{len(det)} events from {det.series.nunique()} series\n{n_below} below diagonal",
        transform=ax.transAxes, va="top", fontsize=8)

# (b) tail recall by duration bin
ax = axes[1]
bins = [(512, 1024, "512–1023"), (1024, 10**9, r"$\geq$1024")]
x = np.arange(len(bins))
width = 0.34
for j, (pol, color) in enumerate((("static", "tab:gray"), ("rolling", "tab:red"))):
    means, lower, upper = [], [], []
    for lo, hi, _ in bins:
        v = det[(det.event_len >= lo) & (det.event_len < hi)][f"{pol}_tail_recall"]
        means.append(v.mean())
        result = cluster["512-1023" if lo == 512 else ">=1024"]
        low, high = result[f"{pol}_ci"]
        lower.append(v.mean() - low)
        upper.append(high - v.mean())
    ax.bar(x + (j - 0.5) * width, means, width, yerr=[lower, upper], capsize=3,
           color=color, alpha=0.85, label=f"{pol} memory")
ax.set_xticks(x)
ax.set_xticklabels([f"{lab}\n$n$={cluster['512-1023' if lo == 512 else '>=1024']['n_events']}"
                    for lo, _, lab in bins])
ax.set_xlabel("Event duration (points)")
ax.set_ylabel("Mean tail recall")
ax.set_ylim(0, 1.02)
ax.legend(frameon=False, fontsize=8, loc="lower left")
ax.set_title("(b) Tail recall by event duration", fontsize=10, loc="left", fontweight="bold")

for ax in axes:
    ax.tick_params(labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "fig_realdata_absorption.pdf", bbox_inches="tight")
print("saved", FIG / "fig_realdata_absorption.pdf")
