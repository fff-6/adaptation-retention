"""R043 (P1-02 第二轮): 容量条件 ≥20 seeds 确认（v6 套件 80 条）。

对照设计：
  策略 {rolling（吸收端）, static（无吸收对照）}；
  表示 {raw（z-norm 窗口）, stats（24 维统计特征）}；C ∈ {8, 16, 32, 64, 128}；k=5。
指标：尾部召回（阈值=前缀 95 分位）、段内污染率、VUS-PR（快速路径）、吸收比（仅记录）。
判据（预注册，写入本脚本即冻结）：
  C1：rolling 的尾部召回在容量条件（段内异常窗数 ≥ C）两侧差异 ≥0.2（raw）；
  C2：static 对照在两側均 ≥0.8（证明效应来自记忆写入而非评分器）；
  C3：20 seeds 的 95% CI（均值±1.96·sem）宽度 ≤0.15。
输出：refine-logs/r043_p1_capacity.csv（每 5 条断点）+ 汇总打印。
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

SUITE = Path(__import__("os").environ.get("ADRD_DATA", Path(__file__).resolve().parents[2] / "data")) / "synthetic" / "v6"
WINDOW, STRIDE, N_POINTS = 512, 32, 4096
C_GRID = (8, 16, 32, 64, 128)
K = 5
WARMUP = 16  # 修复：8 窗时 k=5 的 5 近邻落在反相位邻窗上（正弦基频 1/64、步长 32=半周期），
# 阈值被相位混叠抬高至 ~2.0 导致全场景 recall=0；16 窗校准恢复正常（诊断已验证）。


def vus_pr(labels: np.ndarray, score: np.ndarray, sw: int = 64) -> float:
    return float(generate_curve(labels.astype(int), score, sw, "opt", 250)[-1])


def stat_features(win: np.ndarray) -> np.ndarray:
    w = win - win.mean()
    sd = w.std() + 1e-12
    qs = np.quantile(w, [0.05, 0.25, 0.5, 0.75, 0.95])
    spec = np.abs(np.fft.rfft(w))
    n_spec = len(spec)
    ac = [float(np.corrcoef(w[:-k], w[k:])[0, 1]) for k in (1, 2, 3)]
    ac = [0.0 if not np.isfinite(a) else a for a in ac]
    return np.concatenate([np.array([w.mean(), sd, w.min(), w.max(),
                                     float(np.polyfit(np.arange(len(w)), w, 1)[0]),
                                     float(np.mean(np.abs(np.diff(np.sign(w)))) / 2),
                                     float(np.argmax(spec) / n_spec),
                                     float(spec[:n_spec // 4].sum() / (spec.sum() + 1e-12)),
                                     float(np.mean(w ** 3) / sd ** 3),
                                     float(np.mean(w ** 4) / sd ** 4 - 3)]), qs, ac])


def build_reps(values: np.ndarray) -> dict[str, np.ndarray]:
    n = (len(values) - WINDOW) // STRIDE + 1
    idx = np.arange(n)[:, None] * STRIDE + np.arange(WINDOW)[None, :]
    w = values[idx]
    zw = (w - w.mean(axis=1, keepdims=True)) / (w.std(axis=1, keepdims=True) + 1e-8)
    feats = np.stack([stat_features(x) for x in w])
    mu, sd = feats[:WARMUP].mean(axis=0), feats[:WARMUP].std(axis=0)
    return {"raw": zw, "stats": (feats - mu) / (sd + 1e-12)}


def knn(z: np.ndarray, mem: list[np.ndarray], k: int = K) -> float:
    if len(mem) < 1:
        return 0.0
    q = z / (np.linalg.norm(z) + 1e-12)
    m = np.asarray(mem)
    m = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-12)
    return float(np.sort(1.0 - q @ m.T)[min(k, len(m)) - 1])


def run(rep: np.ndarray, C: int, policy: str, win_anom: np.ndarray) -> dict:
    mem = list(rep[:WARMUP])
    n = len(rep)
    scores = np.zeros(n)
    poll = np.zeros(n)
    for t in range(n):
        scores[t] = knn(rep[t], mem)
        if policy == "rolling":
            # rolling 下记忆 = 最近 C 个已写入窗口（表示无关）
            poll[t] = float(np.mean(win_anom[max(0, t + 1 - C):t + 1]))
            mem.append(rep[t])
            if len(mem) > C:
                mem.pop(0)
        else:
            poll[t] = 0.0  # static：记忆恒为干净前缀
    return {"scores": scores, "poll": poll}


def eval_series(f: Path) -> list[dict]:
    s = np.load(f)
    values, labels = s["values"], s["b_label"]
    L = int(s["dur"])
    n_win = (len(values) - WINDOW) // STRIDE + 1
    starts = np.arange(n_win) * STRIDE
    win_anom = np.array([labels[st:st + WINDOW].any() for st in starts])
    seg = np.where(labels > 0)[0]
    a, b = int(seg[0]), int(seg[-1])
    seg_pts = np.arange(a, b + 1)
    win_idx = np.array([i for i, st in enumerate(starts)
                        if np.intersect1d(np.arange(st, st + WINDOW), seg_pts).size > 0])
    half = max(len(win_idx) // 2, 1)
    rows = []
    reps = build_reps(values)
    for rep_name, rep in reps.items():
        calib = np.array([knn(rep[t], list(rep[:WARMUP])) for t in range(WARMUP)])
        thr = float(np.quantile(calib, 0.95)) + 1e-12
        for policy in ("rolling", "static"):
            for C in C_GRID:
                r = run(rep, C, policy, win_anom)
                sc = r["scores"]
                pts = windows_to_pointwise(sc, starts, N_POINTS, STRIDE, WINDOW)
                vus = vus_pr(labels, pts)
                tail = sc[win_idx[half:]]
                head = sc[win_idx[:half]]
                rows.append({
                    "file": f.stem, "L": L, "seed": int(s["seed"]), "rep": rep_name,
                    "policy": policy, "C": C, "rho_m": L / (C * STRIDE),
                    "anom_windows": len(win_idx),
                    "vus": vus,
                    "tail_recall": float(np.mean(tail > thr)),
                    "absorb_ratio": float(tail.mean() / (head.mean() + 1e-12)),
                    "pollution_seg": float(r["poll"][win_idx].mean()),
                })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    files = sorted(SUITE.glob("*.npz"))
    if args.limit:
        files = files[:args.limit]
    out = Path(__file__).resolve().parents[2] / "legacy" / "results" / f"r043_p1_capacity{args.tag}.csv"
    rows = []
    if out.exists() and not args.limit:
        old = pd.read_csv(out)
        rows = old.to_dict("records")
        done = set(old["file"])
        files = [f for f in files if f.stem not in done]
        print(f"[R043] resume: {len(done)} done, {len(files)} remaining", flush=True)
    t0 = time.time()
    for i, f in enumerate(files):
        rows.extend(eval_series(f))
        if (i + 1) % 5 == 0 or args.limit:
            pd.DataFrame(rows).to_csv(out, index=False)
            print(f"[R043] +{i+1}/{len(files)} ({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"\n[R043] saved {out} ({time.time()-t0:.0f}s, {len(df)} rows)")
    g = df[df.policy == "rolling"].groupby(["rep", "C", "L"])
    summ = g[["rho_m", "tail_recall", "pollution_seg"]].mean().round(3)
    print(summ.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
