"""Real-data sustained-anomaly analysis on TSB-AD-U (350 series, cached MOMENT latents).

Question: does the anomaly-absorption mechanism characterized on controlled
synthetic streams (Section 5) also appear in real benchmark series?

Protocol (window-level, mirrors the controlled-experiment conventions):
- Representation: cached MOMENT-1-base patch latents, mean-pooled per window
  (W=512; per-series adaptive stride recorded in the cache).
- Memory: up to 32 complete windows fully before the first labeled anomaly
  (fallback: first 32 windows, matching the benchmark convention).
- Scoring: cosine k-NN (k=5) against the pre-update memory; rolling = FIFO
  capacity 32, static = fixed initial memory; scoring precedes updating.
- Threshold: 95th percentile of prefix-window scores against the initial
  memory (identical for both policies; paired by construction).
- Events: contiguous label runs. Eligible events start after the memory
  region and have >= MIN_LEN overlapping... length >= MIN_LEN points.
  Head = first half of event-overlapping windows, tail = second half.
  "Initially detected" = head recall > 0.5 under the stated policy.

Outputs per-event CSV, summary CSV, and a paired figure.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from driftgate.tsb import load_univariate  # noqa: E402

CACHE = Path(os.environ.get("ADRD_DATA", ROOT / "data")) / "tsbadu_latents"
OUT = Path(__file__).resolve().parent.parent / "results" / "realdata_tailrecall"
OUT.mkdir(parents=True, exist_ok=True)

W, C, K = 512, 32, 5
MIN_LEN = 512          # primary duration threshold (points)
BINS = [(512, 1024), (1024, 10**9)]  # duration bins (left-closed, right-open)


def knn_score(z: np.ndarray, mem: np.ndarray, k: int = K) -> float:
    if len(mem) == 0:
        return 0.0
    q = z / (np.linalg.norm(z) + 1e-12)
    m = mem / (np.linalg.norm(mem, axis=1, keepdims=True) + 1e-12)
    return float(np.sort(1.0 - q @ m.T)[min(k, len(m)) - 1])


def run_policies(pooled: np.ndarray, init_ids: np.ndarray, first_eval: int):
    """Return (scores_static, scores_rolling) for windows >= first_eval."""
    n = len(pooled)
    sc_static = np.full(n, np.nan)
    sc_roll = np.full(n, np.nan)
    mem0 = pooled[init_ids]
    mem_roll = list(mem0)
    for t in range(first_eval, n):
        sc_static[t] = knn_score(pooled[t], mem0)
        sc_roll[t] = knn_score(pooled[t], np.asarray(mem_roll))
        mem_roll.append(pooled[t])
        if len(mem_roll) > C:
            mem_roll.pop(0)
    return sc_static, sc_roll


def events_from_labels(labels: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], labels, [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))  # [a, b)


def main() -> int:
    t0 = time.time()
    rows = []
    series_stats = []
    caches = sorted(CACHE.glob("*.npz"))
    print(f"{len(caches)} cached series")
    for ci, c in enumerate(caches):
        stem = c.stem
        try:
            values, labels = load_univariate(stem + ".csv")
        except FileNotFoundError:
            print(f"  skip {stem}: raw csv missing")
            continue
        d = np.load(c)
        lat, starts = d["lat"], d["starts"]
        pooled = lat.mean(axis=1).astype(np.float64)
        n = len(values)
        stride = int(np.median(np.diff(starts))) if len(starts) > 1 else 32

        first_anom = int(np.argmax(labels > 0)) if (labels > 0).any() else n
        clean = np.where((starts + W) <= min(first_anom, n))[0]
        fallback = len(clean) < 1
        init_ids = clean[-C:] if not fallback else np.arange(min(C, len(starts)))
        if len(init_ids) < 8:
            series_stats.append({"series": stem, "skipped": "init<8"})
            continue
        first_eval = int(init_ids.max()) + 1

        # threshold: prefix-window scores against initial memory (shared by both policies)
        prefix_scores = np.array([knn_score(pooled[t], pooled[init_ids]) for t in init_ids]) \
            if fallback else np.array([knn_score(pooled[t], pooled[init_ids]) for t in clean])
        if len(prefix_scores) < 8:
            series_stats.append({"series": stem, "skipped": "prefix<8"})
            continue
        thr = float(np.quantile(prefix_scores, 0.95)) + 1e-12

        sc_static, sc_roll = run_policies(pooled, init_ids, first_eval)

        # realized normal-point FPR context (post-prefix normal windows)
        win_anom = np.array([(labels[s:s + W] > 0).any() for s in starts], dtype=bool)
        normal_post = np.array([t for t in range(first_eval, len(starts)) if not win_anom[t]])
        fpr_s = float(np.mean(sc_static[normal_post] > thr)) if len(normal_post) else np.nan
        fpr_r = float(np.mean(sc_roll[normal_post] > thr)) if len(normal_post) else np.nan
        series_stats.append({"series": stem, "skipped": "", "fallback": fallback,
                             "stride": stride, "n_windows": len(starts),
                             "fpr_static": fpr_s, "fpr_rolling": fpr_r,
                             "threshold": thr})

        mem_region_end = int(starts[init_ids.max()] + W)
        for a, b in events_from_labels(labels):
            seg_L = int(b - a)
            if seg_L < MIN_LEN or a < mem_region_end:
                continue
            ids = np.array([t for t in range(first_eval, len(starts))
                            if starts[t] < b and starts[t] + W > a])
            if len(ids) < 4:
                continue
            half = len(ids) // 2
            head, tail = ids[:half], ids[half:]
            row = {"series": stem, "event_start": a, "event_len": seg_L,
                   "stride": stride, "rho_m": seg_L / (C * stride),
                   "n_windows": len(ids), "threshold": thr}
            for tag, sc in (("static", sc_static), ("rolling", sc_roll)):
                hr = float(np.mean(sc[head] > thr))
                tr = float(np.mean(sc[tail] > thr))
                eps = 1e-12
                row[f"{tag}_head_recall"] = hr
                row[f"{tag}_tail_recall"] = tr
                row[f"{tag}_score_ratio"] = float(np.mean(sc[tail]) / (np.mean(sc[head]) + eps))
            rows.append(row)
        if (ci + 1) % 50 == 0:
            print(f"  {ci + 1}/{len(caches)} series, {len(rows)} events ({time.time() - t0:.0f}s)",
                  flush=True)

    ev = pd.DataFrame(rows)
    ss = pd.DataFrame(series_stats)
    ev.to_csv(OUT / "realdata_tailrecall_events.csv", index=False)
    ss.to_csv(OUT / "realdata_tailrecall_series.csv", index=False)
    print(f"events: {len(ev)} from {ev.series.nunique() if len(ev) else 0} series; "
          f"saved to {OUT}")

    # ---- paired summary conditioned on initial detection ----
    from scipy import stats
    out = []
    for lo, hi in BINS + [(MIN_LEN, 10**9)]:
        sub = ev[(ev.event_len >= lo) & (ev.event_len < hi)]
        label = f"[{lo},{hi})" if hi < 10**9 else f">={lo}"
        for cond, mask in (
            ("rolling-head-detected", sub.rolling_head_recall > 0.5),
            ("static-head-detected", sub.static_head_recall > 0.5),
            ("either-head-detected", (sub.rolling_head_recall > 0.5) | (sub.static_head_recall > 0.5)),
        ):
            s = sub[mask]
            if len(s) < 5:
                continue
            diff = s.rolling_tail_recall - s.static_tail_recall
            try:
                p = stats.wilcoxon(diff[diff != 0]).pvalue if (diff != 0).any() else 1.0
            except ValueError:
                p = 1.0
            out.append({
                "duration_bin": label, "condition": cond, "n_events": len(s),
                "n_series": s.series.nunique(),
                "static_tail_recall": s.static_tail_recall.mean(),
                "rolling_tail_recall": s.rolling_tail_recall.mean(),
                "mean_diff_roll_minus_static": diff.mean(),
                "median_score_ratio_static": s.static_score_ratio.median(),
                "median_score_ratio_rolling": s.rolling_score_ratio.median(),
                "wilcoxon_p": p,
            })
    summ = pd.DataFrame(out)
    summ.to_csv(OUT / "realdata_tailrecall_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(summ.to_string(index=False))
    print(f"FPR context: static={ss.fpr_static.mean():.3f} rolling={ss.fpr_rolling.mean():.3f} "
          f"(mean over evaluated series)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
