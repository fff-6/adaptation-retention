"""R044 (P1-02 第二轮): 窗口/步长变化——ρ_w=L/W 与 ρ_m=L/(C·s) 的组织力比较。

设计：raw 表示（原生支持任意 W，无需 padding，符合 CODEX 记录要求）；
  W ∈ {128, 256, 512} × s ∈ {16, 32, 64} × C ∈ {16, 32, 64}；k=5；rolling 策略 + static 对照。
  套件：v2 异常 cells（L∈{64,256,512}，5 seeds）+ v4b（L∈{1024,2048}，5 seeds）。
判据（冻结）：ρ_m 与 ρ_w 分别对尾部召回的一元 R²，哪个更高；跨 (W,s) 变换下
  容量条件（ρ_m≈1 或按 R043 修正阈值）是否仍组织吸收。
输出：refine-logs/r044_p1_ws.csv（断点）+ 汇总打印。
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party" / "TSB-AD"))
from driftgate.latents import windows_to_pointwise  # noqa: E402
from TSB_AD.evaluation.basic_metrics import generate_curve  # noqa: E402

ROOT = Path(__import__('os').environ.get('ADRD_REPO', Path(__file__).resolve().parents[2]))
DATA = Path(__import__('os').environ.get('ADRD_DATA', ROOT / 'data'))
W_GRID = (128, 256, 512)
S_GRID = (16, 32, 64)
C_GRID = (16, 32, 64)
K = 5


def vus_pr(labels: np.ndarray, score: np.ndarray, sw: int = 64) -> float:
    return float(generate_curve(labels.astype(int), score, sw, "opt", 250)[-1])


def raw_rep(values: np.ndarray, W: int, s: int) -> tuple[np.ndarray, np.ndarray]:
    n = (len(values) - W) // s + 1
    idx = np.arange(n)[:, None] * s + np.arange(W)[None, :]
    w = values[idx]
    return (w - w.mean(axis=1, keepdims=True)) / (w.std(axis=1, keepdims=True) + 1e-8), np.arange(n) * s


def knn(z: np.ndarray, mem: list[np.ndarray], k: int = K) -> float:
    if len(mem) < 1:
        return 0.0
    q = z / (np.linalg.norm(z) + 1e-12)
    m = np.asarray(mem)
    m = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-12)
    return float(np.sort(1.0 - q @ m.T)[min(k, len(m)) - 1])


def seg_windows(starts: np.ndarray, a: int, b: int, W: int) -> np.ndarray:
    seg = np.arange(a, b + 1)
    return np.array([i for i, st in enumerate(starts)
                     if np.intersect1d(np.arange(st, st + W), seg).size > 0], dtype=int)


def eval_series(values: np.ndarray, labels: np.ndarray, prefill_end: int,
                meta: dict) -> list[dict]:
    n_points = len(values)
    seg = np.where(labels > 0)[0]
    bounds = np.where(np.diff(seg) > 32)[0]
    s0 = np.concatenate([[0], bounds + 1])
    e0 = np.concatenate([bounds, [len(seg) - 1]])
    lens = np.array([seg[e] - seg[st] + 1 for st, e in zip(s0, e0)])
    i = int(np.argmax(lens))
    a, b = int(seg[s0[i]]), int(seg[e0[i]])
    L = b - a + 1
    rows = []
    for W in W_GRID:
        for s in S_GRID:
            rep, starts = raw_rep(values, W, s)
            win_anom = np.array([labels[st:st + W].any() for st in starts])
            mem_idx = np.where(starts + W <= prefill_end)[0]
            if len(mem_idx) < 2:
                continue
            win_idx = seg_windows(starts, a, b, W)
            if len(win_idx) < 2:
                continue
            half = max(len(win_idx) // 2, 1)
            calib = np.array([knn(rep[t], list(rep[mem_idx])) for t in mem_idx])
            thr = float(np.quantile(calib, 0.95)) + 1e-12
            for C in C_GRID:
                for policy in ("rolling", "static"):
                    mem = list(rep[mem_idx][-C:])
                    sc = np.zeros(len(rep))
                    for t in range(len(rep)):
                        sc[t] = knn(rep[t], mem)
                        if policy == "rolling":
                            mem.append(rep[t])
                            if len(mem) > C:
                                mem.pop(0)
                    pts = windows_to_pointwise(sc, starts, n_points, s, W)
                    tail = sc[win_idx[half:]]
                    rows.append({**meta, "W": W, "s": s, "C": C, "policy": policy,
                                 "L": L, "rho_m": L / (C * s), "rho_w": L / W,
                                 "vus": vus_pr(labels, pts),
                                 "tail_recall": float(np.mean(tail > thr))})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    out = ROOT / "legacy" / "results" / f"r044_p1_ws{args.tag}.csv"
    rows = []
    if out.exists() and not args.limit:
        old = pd.read_csv(out)
        rows = old.to_dict("records")
        done = set(zip(old.suite, old.file))
        print(f"[R044] resume: {len(done)} done", flush=True)
    else:
        done = set()
    tasks = []
    v2 = ROOT / "data" / "synthetic" / "v2"
    for f in sorted(v2.glob("*.npz")):
        s = np.load(f)
        if str(s["duration"]) in ("l64", "l256", "l512"):
            tasks.append(("v2", f, s["values"], s["anomaly_label"], 1024,
                          {"suite": "v2", "file": f.stem, "drift": str(s["drift"]),
                           "duration": str(s["duration"]), "seed": int(s["seed"])}))
    v4b = ROOT / "data" / "synthetic" / "v4b"
    for f in sorted(v4b.glob("*.npz")):
        s = np.load(f)
        tasks.append(("v4b", f, s["values"], s["b_label"], 768,
                      {"suite": "v4b", "file": f.stem, "drift": "none",
                       "duration": f"L{int(s['dur'])}", "seed": int(s["seed"])}))
    if args.limit:
        tasks = tasks[:args.limit]
    t0 = time.time()
    for i, (suite, f, values, labels, prefill, meta) in enumerate(tasks):
        if (suite, meta["file"]) in done:
            continue
        rows.extend(eval_series(values, labels, prefill, meta))
        if (i + 1) % 5 == 0 or args.limit:
            pd.DataFrame(rows).to_csv(out, index=False)
            print(f"[R044] +{i+1}/{len(tasks)} ({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    df = pd.DataFrame(rows)
    print(f"\n[R044] saved {out} ({time.time()-t0:.0f}s, {len(df)} rows)")
    roll = df[df.policy == "rolling"]
    from scipy import stats as sps
    print("\n一元 R²（tail_recall, rolling）:")
    for name in ("rho_m", "rho_w"):
        x = np.log(roll[name])
        r = sps.pearsonr(x, roll.tail_recall).statistic
        print(f"  log {name}: r={r:+.3f} R²={r**2:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
