"""Final-round mechanism analyses (E02 + E03), all from cached latents/labels.

E02 (representation geometry): same rolling memory composition (rolling writes,
label-based contamination), scored under different representations. Per suite
and representation: tail contamination, anomalous-neighbor fraction, tail kNN
cosine distance, prefix threshold (95th percentile of prefix scores), and tail
recall. Demonstrates that contamination is identical across representations
while detection behavior differs (Sec. 6.7(ii)).
Output: refine-logs/e02_geometry.csv

E03 (window-label rules): rolling-memory segment contamination under any-hit /
majority / end-point window labels plus the continuous anomalous-point
fraction, C=32, and the log-linear R^2 of contamination against rho_m under
each rule. Output: refine-logs/e03_label_rules.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__import__("os").environ.get("ADRD_REPO", Path(__file__).resolve().parents[2]))
DATA = Path(__import__("os").environ.get("ADRD_DATA", ROOT / "data"))
WINDOW, STRIDE, K = 512, 32, 5


def stat_features(win: np.ndarray) -> np.ndarray:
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


def knn(z: np.ndarray, mem: np.ndarray, k: int = K) -> tuple[float, np.ndarray]:
    q = z / (np.linalg.norm(z) + 1e-12)
    m = mem / (np.linalg.norm(mem, axis=1, keepdims=True) + 1e-12)
    d = 1.0 - q @ m.T
    order = np.argsort(d)
    kk = min(k, len(m))
    return float(d[order[kk - 1]]), order[:kk]


def win_labels(point_labels: np.ndarray, starts: np.ndarray) -> dict[str, np.ndarray]:
    cov = point_labels[starts[:, None] + np.arange(WINDOW)[None, :]]
    frac = cov.mean(axis=1)
    return {"any_hit": cov.any(axis=1).astype(float),
            "majority": (frac >= 0.5).astype(float),
            "end_point": point_labels[np.minimum(starts + WINDOW - 1,
                                                 len(point_labels) - 1)].astype(float),
            "continuous": frac}


def get_labels(s: np.lib.npyio.NpzFile) -> np.ndarray:
    return s["b_label"] if "b_label" in s.files else s["anomaly_label"]


def e02() -> None:
    rows = []
    # (suite, warmup, reps)
    jobs = [("v4b", 8, ("moment", "raw", "stats")), ("v6", 16, ("raw", "stats"))]
    C = 32
    for suite, warmup, rep_names in jobs:
        lat_dir = DATA / "synthetic" / f"{suite}_latents"
        files = sorted((DATA / "synthetic" / suite).glob("*.npz"))
        for sf in files:
            s = np.load(sf)
            b_label = get_labels(s)
            values = s["values"]
            lf = lat_dir / sf.name
            if lf.exists():
                lat, starts = np.load(lf)["lat"], np.load(lf)["starts"]
                pooled = lat.mean(axis=1)
            else:
                pooled = None
                starts = np.arange(0, len(values) - WINDOW + 1, STRIDE)
            idx = starts[:, None] + np.arange(WINDOW)[None, :]
            w = values[idx]
            raw = (w - w.mean(axis=1, keepdims=True)) / (w.std(axis=1, keepdims=True) + 1e-8)
            feats = np.stack([stat_features(x) for x in w])
            mu, sd = feats[:warmup].mean(axis=0), feats[:warmup].std(axis=0)
            stats = (feats - mu) / (sd + 1e-12)
            reps = {"moment": pooled, "raw": raw, "stats": stats}
            reps = {k: v for k, v in reps.items() if v is not None}
            wl = win_labels(b_label, starts)["any_hit"]
            n = len(starts)
            seg = np.where(wl > 0)[0]
            if not len(seg):
                continue
            h = len(seg) // 2
            tail = set(seg[h:].tolist())
            for rep_name in rep_names:
                rep = reps[rep_name]
                mem_idx = list(range(min(warmup, n)))
                mem = [rep[i] for i in mem_idx]
                calib = np.array([knn(rep[t], np.asarray(mem))[0] for t in mem_idx])
                thr = float(np.quantile(calib, 0.95)) if len(calib) else 1e12
                hits, tot, dists, nbrs, contams = 0, 0, [], [], []
                for t in range(warmup, n):
                    mem_a = np.asarray(mem)
                    dist, nbr = knn(rep[t], mem_a)
                    if t in tail:
                        tot += 1
                        hits += int(dist > thr)
                        dists.append(dist)
                        nbrs.append(float(np.mean([wl[mem_idx[i]] for i in nbr])))
                        contams.append(float(np.mean([wl[i] for i in mem_idx])))
                    mem_idx.append(t)
                    mem.append(rep[t])
                    if len(mem) > C:
                        mem_idx.pop(0)
                        mem.pop(0)
                rows.append({"file": lf.stem, "suite": suite, "rep": rep_name,
                             "C": C, "tail_recall": hits / max(tot, 1),
                             "knn_dist_mean": float(np.mean(dists)),
                             "anom_neighbor_frac": float(np.mean(nbrs)),
                             "contamination": float(np.mean(contams)),
                             "threshold": thr})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "legacy" / "results" / "e02_geometry.csv", index=False)
    agg = df.groupby(["suite", "rep"])[["tail_recall", "knn_dist_mean",
                                        "anom_neighbor_frac", "contamination"]].mean()
    print(agg.round(3))


def e03() -> None:
    rows = []
    C = 32
    for suite in ("v2", "v4b"):
        lat_dir = DATA / "synthetic" / f"{suite}_latents"
        for lf in sorted(lat_dir.glob("*.npz")):
            s = np.load(ROOT / "data" / "synthetic" / suite / lf.name)
            b_label = get_labels(s)
            starts = np.load(lf)["starts"]
            if "dur" in s.files:
                L = int(s["dur"])
            else:
                dstr = str(s["duration"])
                L = int(dstr[1:]) if dstr.startswith("l") and dstr[1:].isdigit() else (12 if dstr == "short" else 0)
            dur = s["duration"] if "duration" in s.files else b""
            wl = win_labels(b_label, starts)
            seg = np.where(wl["any_hit"] > 0)[0]
            if not len(seg) or L <= 0:
                continue
            rho_m = L / (C * STRIDE)
            for rule, lab in wl.items():
                contams = [float(lab[max(0, t - C + 1):t + 1].mean()) for t in seg]
                rows.append({"file": lf.stem, "suite": suite, "rule": rule,
                             "L": L, "rho_m": rho_m,
                             "seg_contam_mean": float(np.mean(contams)),
                             "n_anom_windows": float(lab.sum())})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "legacy" / "results" / "e03_label_rules.csv", index=False)
    print(df.groupby("rule")[["seg_contam_mean", "n_anom_windows"]].mean().round(3))
    for rule, g in df.groupby("rule"):
        x = np.log(g.rho_m.clip(1e-3))
        r2 = float(np.corrcoef(x, g.seg_contam_mean)[0, 1] ** 2)
        print(f"E03 {rule:11s}: R^2(log rho_m -> contam) = {r2:.3f}")


if __name__ == "__main__":
    e02()
    e03()
