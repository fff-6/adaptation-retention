"""Supplementary slope chart of forward vs retrospective VUS-PR (Table 1 values).

Rendered for earlier manuscript versions; the current manuscript reports the
same values in Table 1 without a figure.

Data: results/shared/temporal_protocol_comparison.csv
(six window-based configurations, n=350 series, TSB-AD-U).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "shared" / "temporal_protocol_comparison.csv"
OUT = ROOT / "figures" / "fig_temporal_assignment.pdf"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                     "axes.labelsize": 9.5, "axes.titlesize": 9.5,
                     "xtick.labelsize": 9, "ytick.labelsize": 8.5,
                     "legend.fontsize": 8.5, "pdf.fonttype": 42,
                     "ps.fonttype": 42})

df = pd.read_csv(DATA)
window_configs = ["static_knn", "rolling_knn", "frozen_anchor", "memstream_beta",
                  "raw_static_knn", "raw_rolling_knn"]
name = {"static_knn": "Static KNN", "rolling_knn": "Rolling KNN",
        "frozen_anchor": "Frozen anchor", "memstream_beta": "MemStream beta gate",
        "raw_static_knn": "Raw-window static KNN", "raw_rolling_knn": "Raw-window rolling KNN"}
style = {"static_knn": dict(color="#3f72a5", marker="o", ls="-"),
         "rolling_knn": dict(color="#c8494d", marker="o", ls="-"),
         "frozen_anchor": dict(color="#368d4a", marker="^", ls="-"),
         "memstream_beta": dict(color="#b28a3c", marker="s", ls="-"),
         "raw_static_knn": dict(color="#7d5ba6", marker="^", ls="--"),
         "raw_rolling_knn": dict(color="#8a8f98", marker="s", ls="--")}
rank_fwd, rank_ret = {}, {}
rows = {}
for det in window_configs:
    r = df[df.detector.eq(det)]
    if len(r) != 1 or pd.isna(r.corrected_retrospective_mean.iloc[0]):
        raise ValueError(f"Expected exactly one complete Table 1 row for {det}")
    rows[det] = r.iloc[0]
    rank_fwd[det] = int(r.ranking_forward.iloc[0])
    rank_ret[det] = int(r.ranking_retrospective.iloc[0])

assert len(rows) == 6
for column, rank in [("corrected_forward_mean", rank_fwd),
                     ("corrected_retrospective_mean", rank_ret)]:
    expected = sorted(rows, key=lambda det: rows[det][column], reverse=True)
    assert [rank[det] for det in expected] == list(range(1, 7))

fig, ax = plt.subplots(figsize=(8.8, 3.7))
fig.subplots_adjust(left=.09, right=.99, bottom=.21, top=.91)
x0, x1 = 0.0, 1.0


def dodged(ys, min_gap):
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    pos = [ys[i] for i in order]
    for k in range(1, len(pos)):
        if pos[k] - pos[k - 1] < min_gap:
            pos[k] = pos[k - 1] + min_gap
    out = [0.0] * len(ys)
    for rank, i in enumerate(order):
        out[i] = pos[rank]
    return out


fwd = [r.corrected_forward_mean for r in rows.values()]
ret = [r.corrected_retrospective_mean for r in rows.values()]
fwd_pos = dodged(fwd, 0.027)
ret_pos = dodged(ret, 0.027)
for k, (det, r) in enumerate(rows.items()):
    st = style[det]
    lw = 2.0 if det in ("static_knn", "rolling_knn") else 1.3
    ax.plot([x0, x1], [r.corrected_forward_mean, r.corrected_retrospective_mean],
            color=st["color"], ls=st["ls"], lw=lw, zorder=2,
            marker=st["marker"], ms=5.5, mec="white", mew=.6)
    ax.text(-.15, fwd_pos[k],
            f"{name[det]} ({rank_fwd[det]}) {r.corrected_forward_mean:.4f}",
            ha="right", va="center", fontsize=8.5, color=st["color"])
    ax.plot([-.12, -.04, x0], [fwd_pos[k], fwd_pos[k], r.corrected_forward_mean],
            color=st["color"], lw=.6)
    ax.text(1.15, ret_pos[k],
            f"{r.corrected_retrospective_mean:.4f} ({rank_ret[det]}) {name[det]}",
            ha="left", va="center", fontsize=8.5, color=st["color"])
    ax.plot([x1, 1.04, 1.12], [r.corrected_retrospective_mean, ret_pos[k], ret_pos[k]],
            color=st["color"], lw=.6)
ax.set_xlim(-1.55, 2.55)
ax.set_ylim(0.08, 0.46)
ax.set_xticks([x0, x1])
ax.set_xticklabels(["Forward\n(latest completed\nwindow score)", "Retrospective\n(overlap-averaged\nwindow scores)"])
ax.set_ylabel("Macro-average VUS-PR")
ax.grid(axis="y", alpha=.22, linewidth=.6)
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Score assignment and detector ranking ($n=350$ series)",
             loc="left", fontweight="bold")
fig.savefig(OUT, bbox_inches="tight", pad_inches=.035)
print(f"saved {OUT}")
