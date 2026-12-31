"""Calibration-overlap audit for the geometry table (Table 5 / Table S1) and the
threshold-only calibration experiment (Appendix A.3).

Motivation: the original calibration protocols score prefix windows against a
reference that contains those same windows (self-matching, distance 0 enters the
k-NN neighborhood). This audit recomputes thresholds and tail recalls under
three calibration variants on identical rolling-memory score trajectories:

- original      : original protocol (queries = reference windows, self-match kept)
- self-excluded : same queries and reference, identical entry excluded per query
- index-excluded: queries outside the reference (LOO over pre-anomaly windows when
            the reference spans all but one pre-anomaly window)

Part A: v4b (warmup 8; moment/raw/stats) and v6 (warmup 16; raw/stats),
replicating m6_e02_e03_geometry.py (C=32, any-hit, tail = second half of
anomaly-overlapping windows).
Part B: threshold-only experiment of Appendix A.3 (v6 seeds 60-79, L=1024,
raw windows, rolling C=8, initial memory = windows 8..15, scoring from window
16, tail = last 24 anomaly-overlapping windows; thresholds from 16 queries
against 16- and 8-window references).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent.parent / "results" / "calibration_audit"
OUT.mkdir(parents=True, exist_ok=True)

WINDOW, STRIDE, K = 512, 32, 5


def knn(z: np.ndarray, mem: np.ndarray, k: int = K) -> float:
    if len(mem) == 0:
        return 0.0
    q = z / (np.linalg.norm(z) + 1e-12)
    m = mem / (np.linalg.norm(mem, axis=1, keepdims=True) + 1e-12)
    return float(np.sort(1.0 - q @ m.T)[min(k, len(m)) - 1])


def stat_features(win: np.ndarray) -> np.ndarray:
    # identical to scripts/m6_e02_e03_geometry.py
    w = win - win.mean()
    sd = w.std() + 1e-12
    qs = np.quantile(w, [0.05, 0.25, 0.5, 0.75, 0.95])
    spec = np.abs(np.fft.rfft(w))
    n_spec = len(spec)
    ac = [float(np.corrcoef(w[:-k], w[k:])[0, 1]) for k in (1, 2, 3)]
    ac = [0.0 if not np.isfinite(a) else a for a in ac]
    base = np.array([w.mean(), sd, w.min(), w.max(),
                     float(np.polyfit(np.arange(len(w)), w, 1)[0]),
                     float(np.mean(np.abs(np.diff(np.sign(w)))) / 2),
                     float(np.argmax(spec) / n_spec),
                     float(spec[:n_spec // 4].sum() / (spec.sum() + 1e-12)),
                     float(np.mean(w ** 3) / sd ** 3),
                     float(np.mean(w ** 4) / sd ** 4 - 3)])
    return np.concatenate([base, qs, ac])


def build_reps(values: np.ndarray, warmup: int, lat_file: Path | None):
    n_win = (len(values) - WINDOW) // STRIDE + 1
    starts = np.arange(n_win) * STRIDE
    idx = starts[:, None] + np.arange(WINDOW)[None, :]
    w = values[idx]
    raw = (w - w.mean(axis=1, keepdims=True)) / (w.std(axis=1, keepdims=True) + 1e-8)
    feats = np.stack([stat_features(x) for x in w])
    mu, sd = feats[:warmup].mean(axis=0), feats[:warmup].std(axis=0)
    reps = {"raw": raw, "stats": (feats - mu) / (sd + 1e-12)}
    if lat_file is not None and lat_file.exists():
        d = np.load(lat_file)
        reps["moment"] = d["lat"].mean(axis=1).astype(np.float64)
    return reps, starts


def q95(x) -> float:
    return float(np.quantile(np.asarray(x, dtype=float), 0.95)) + 1e-12


def calib_variants(rep: np.ndarray, ref_ids: list[int], pre_ids: list[int]):
    """Return dict variant -> threshold. pre_ids = pre-anomaly window ids."""
    ref = np.asarray(ref_ids)
    ref_set = set(ref_ids)
    # orig: queries = reference windows
    orig = [knn(rep[t], rep[ref]) for t in ref_ids]
    # noself: same queries, self entry excluded
    noself = [knn(rep[t], rep[[i for i in ref_ids if i != t]]) for t in ref_ids]
    # disjoint: LOO over pre-anomaly windows, reference = len(ref) other pre windows
    queries = [q for q in pre_ids]
    dis = []
    for q in queries:
        others = [i for i in pre_ids if i != q]
        r = others[: len(ref_ids)] if len(others) >= len(ref_ids) else others
        dis.append(knn(rep[q], rep[np.asarray(r)]))
    return {"original": q95(orig), "self-excluded": q95(noself), "index-excluded": q95(dis),
            "n_calib_original": len(orig), "n_calib_disjoint": len(dis)}


def rolling_scores(rep: np.ndarray, mem0: list[int], C: int, first_eval: int):
    n = len(rep)
    sc = np.full(n, np.nan)
    mem = list(mem0)
    for t in range(first_eval, n):
        sc[t] = knn(rep[t], rep[np.asarray(mem)])
        mem.append(t)
        if len(mem) > C:
            mem.pop(0)
    return sc


def part_a() -> pd.DataFrame:
    rows = []
    jobs = [("v4b", 8, ("moment", "raw", "stats")), ("v6", 16, ("raw", "stats"))]
    C = 32
    for suite, warmup, rep_names in jobs:
        lat_dir = Path(os.environ.get("ADRD_DATA", ROOT / "data")) / "synthetic" / f"{suite}_latents"
        for sf in sorted((Path(os.environ.get("ADRD_DATA", ROOT / "data")) / "synthetic" / suite).glob("*.npz")):
            s = np.load(sf)
            labels = s["b_label"] if "b_label" in s.files else s["anomaly_label"]
            values = s["values"]
            reps, starts = build_reps(values, warmup, lat_dir / sf.name)
            win_anom = np.array([labels[st:st + WINDOW].any() for st in starts])
            pre_ids = list(np.where(~win_anom)[0])
            seg = np.where(win_anom)[0]
            if not len(seg):
                continue
            h = len(seg) // 2
            tail = seg[h:]
            for rn in rep_names:
                if rn not in reps:
                    continue
                rep = reps[rn]
                ref_ids = list(range(min(warmup, len(rep))))
                thrs = calib_variants(rep, ref_ids, pre_ids)
                sc = rolling_scores(rep, ref_ids, C, warmup)
                dist_tail = float(np.nanmean(sc[tail]))
                for variant in ("original", "self-excluded", "index-excluded"):
                    rows.append({"part": "A", "suite": suite, "file": sf.stem,
                                 "rep": rn, "variant": variant,
                                 "threshold": thrs[variant],
                                 "tail_recall": float(np.mean(sc[tail] > thrs[variant])),
                                 "tail_dist_mean": dist_tail,
                                 "n_calib": thrs["n_calib_original"] if variant != "index-excluded"
                                 else thrs["n_calib_disjoint"]})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "partA_geometry_calibration_variants.csv", index=False)
    agg = df.groupby(["suite", "rep", "variant"])[["threshold", "tail_recall"]].mean()
    print("=== Part A: geometry table under calibration variants ===")
    print(agg.round(4).to_string())
    return df


def part_b() -> pd.DataFrame:
    rows = []
    files = sorted((Path(os.environ.get("ADRD_DATA", ROOT / "data")) / "synthetic" / "v6").glob("step_L1024_s0[6-7]*.npz"))
    files = [f for f in files if 60 <= int(f.stem.split("_s")[-1]) <= 79]
    print(f"Part B: {len(files)} v6 L1024 streams (seeds 60-79)")
    for sf in files:
        s = np.load(sf)
        labels = s["b_label"] if "b_label" in s.files else s["anomaly_label"]
        values = s["values"]
        reps, starts = build_reps(values, 16, None)
        rep = reps["raw"]
        win_anom = np.array([labels[st:st + WINDOW].any() for st in starts])
        pre_ids = list(np.where(~win_anom)[0])
        seg = np.where(win_anom)[0]
        tail = seg[-24:]  # Appendix A.3: final 24 anomaly-overlapping windows
        # rolling C=8, initial memory = windows 8..15, scoring from window 16
        sc = rolling_scores(rep, list(range(8, 16)), 8, 16)
        # T16: 16 queries (0..15) vs ref 0..15 ; T8: same queries vs ref 8..15
        v16 = calib_variants(rep, list(range(16)), pre_ids)
        q_0_15 = list(range(16))
        ref8 = list(range(8, 16))
        t8_orig = q95([knn(rep[t], rep[ref8]) for t in q_0_15])
        t8_noself = q95([knn(rep[t], rep[[i for i in ref8 if i != t]]) for t in q_0_15])
        t8_dis = q95([knn(rep[q], rep[ref8]) for q in pre_ids if q not in ref8])
        for name, thr in (("T16_original", v16["original"]), ("T16_self-excluded", v16["self-excluded"]),
                          ("T16_index-excluded", v16["index-excluded"]),
                          ("T8_original", t8_orig), ("T8_self-excluded", t8_noself),
                          ("T8_index-excluded", t8_dis)):
            rows.append({"part": "B", "file": sf.stem, "variant": name,
                         "threshold": thr,
                         "tail_recall": float(np.mean(sc[tail] > thr))})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "partB_threshold_only_variants.csv", index=False)
    agg = df.groupby("variant")[["threshold", "tail_recall"]].mean()
    print("=== Part B: threshold-only experiment under calibration variants ===")
    print(agg.round(4).to_string())
    return df


if __name__ == "__main__":
    part_a()
    part_b()
    print(f"saved to {OUT}")
