"""R041 (P1-02 第一轮): 时间尺度与记忆污染机制——归一化时间尺度能否解释异常吸收？

设计（CODEX_RESEARCH_PLAN P1-02）：
  固定 W=512/s=32/k=5，滚动 FIFO 记忆（另设 β 门控变体以观测写入率 <1 的情形），
  C ∈ {8, 16, 32, 64, 128}；L 来自既有缓存：v2（MOMENT latents，L≈12/64/256/512，
  drift none/settle）+ v4b（L∈{1024, 2048}，none 背景，吸收区）。第二表示 = raw 窗口。
  名义替换时间 Cs 仅为满库+每窗写入的 FIFO 上限；同时实测写入速率、正常条目存活时间、
  有效记忆跨度，计算 ρ_w=L/W、ρ_m=L/(C·s)、ρ_eff=L/实测跨度。
指标（每序列 × 表示 × 策略 × C × 异常段）：
  吸收比（段后半/前半窗口均分）、尾部召回（阈值=前缀 95 分位）、段内平均污染率
  （记忆中异常来源条目的比例，any-hit 标签）、段首/段末有效记忆跨度（点）、
  实际写入速率、正常条目存活时间（窗）、段后恢复时间（4 窗连续低于阈值，删失记录）、
  VUS-PR（对称映射）。
留出验证设计：v2 cells（L≤512）拟合 ρ_m→吸收比 关系，v4b cells（L≥1024）检验外推。
输出：refine-logs/r041_p1_timescale.csv + 汇总打印。不覆盖历史结果。
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party" / "TSB-AD"))
from driftgate.latents import windows_to_pointwise  # noqa: E402
from TSB_AD.evaluation.basic_metrics import generate_curve  # noqa: E402

ROOT = Path(__import__("os").environ.get("ADRD_REPO", Path(__file__).resolve().parents[2]))
DATA = Path(__import__("os").environ.get("ADRD_DATA", ROOT / "data"))
WINDOW, STRIDE = 512, 32
K = 5
C_GRID = (8, 16, 32, 64, 128)
RECOVERY_CONFIRM = 4


def knn(z: np.ndarray, mem: list[tuple[int, np.ndarray]], k: int = K) -> float:
    if len(mem) < 1:
        return 0.0
    q = z / (np.linalg.norm(z) + 1e-12)
    m = np.asarray([v for _, v in mem])
    m = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-12)
    return float(np.sort(1.0 - q @ m.T)[min(k, len(m)) - 1])


def run_tracked(rep: np.ndarray, mem0_idx: np.ndarray, C: int, policy: str,
                beta: float | None, win_anom: np.ndarray) -> dict:
    """带追踪的在线循环。mem 元素 = (源窗口索引, 向量)。

    返回每窗分数 + 每窗污染率 + 每窗最旧条目跨度 + 写入速率 + 正常条目存活时间。
    """
    mem: list[tuple[int, np.ndarray]] = [(int(i), rep[i]) for i in mem0_idx][-C:]
    n = len(rep)
    scores = np.zeros(n)
    pollution = np.zeros(n)
    span_pts = np.zeros(n)
    writes = 0
    survival: list[int] = []  # 被驱逐正常条目的存活窗数
    for t in range(n):
        a = knn(rep[t], mem)
        scores[t] = a
        if mem:
            pollution[t] = float(np.mean([win_anom[i] for i, _ in mem]))
            span_pts[t] = (t - mem[0][0]) * STRIDE
        do_write = policy == "rolling" or (policy == "beta" and beta is not None and a <= beta)
        if do_write:
            mem.append((t, rep[t]))
            writes += 1
            if len(mem) > C:
                evicted = mem.pop(0)
                if not win_anom[evicted[0]]:
                    survival.append(t - evicted[0])
    return {"scores": scores, "pollution": pollution, "span": span_pts,
            "write_rate": writes / n, "survival_mean": float(np.mean(survival)) if survival else np.nan}


def label_windows(starts: np.ndarray, labels: np.ndarray) -> np.ndarray:
    out = np.zeros(len(starts), dtype=bool)
    for i, st in enumerate(starts):
        seg = labels[st:st + WINDOW]
        out[i] = bool(seg.any())
    return out


def segments(labels: np.ndarray) -> list[tuple[int, int]]:
    idx = np.where(labels > 0)[0]
    if not len(idx):
        return []
    bounds = np.where(np.diff(idx) > STRIDE)[0]
    s0 = np.concatenate([[0], bounds + 1])
    e0 = np.concatenate([bounds, [len(idx) - 1]])
    return [(int(idx[a]), int(idx[b])) for a, b in zip(s0, e0)]


def seg_windows(starts: np.ndarray, a: int, b: int) -> np.ndarray:
    seg = np.arange(a, b + 1)
    return np.array([i for i, st in enumerate(starts)
                     if np.intersect1d(np.arange(st, st + WINDOW), seg).size > 0], dtype=int)


def raw_rep(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = (len(values) - WINDOW) // STRIDE + 1
    idx = np.arange(n)[:, None] * STRIDE + np.arange(WINDOW)[None, :]
    w = values[idx]
    return (w - w.mean(axis=1, keepdims=True)) / (w.std(axis=1, keepdims=True) + 1e-8), np.arange(n) * STRIDE


def eval_one(rep: np.ndarray, starts: np.ndarray, labels: np.ndarray, prefill_end: int,
             n_points: int) -> list[dict]:
    win_anom = label_windows(starts, labels)
    mem_idx = np.where(starts + WINDOW <= prefill_end)[0]
    segs = segments(labels)
    rows = []
    for C in C_GRID:
        mem0 = rep[mem_idx][-C:]
        calib = np.array([knn(rep[t], [(int(i), rep[i]) for i in mem_idx[-C:]]) for t in mem_idx])
        thr = float(np.quantile(calib, 0.95)) + 1e-12
        beta = float(np.median(calib)) * 2.0
        for policy in ("rolling", "beta"):
            tr = run_tracked(rep, mem_idx, C, policy, beta, win_anom)
            sc = tr["scores"]
            pts = windows_to_pointwise(sc, starts, n_points, STRIDE, WINDOW)
            vus = float(generate_curve(labels.astype(int), pts, 64, "opt", 250)[-1])
            for (a, b) in segs:
                L = b - a + 1
                idx = seg_windows(starts, a, b)
                if len(idx) < 2:
                    continue
                half = max(len(idx) // 2, 1)
                head, tail = sc[idx[:half]], sc[idx[half:]]
                # 恢复时间：段末后 4 窗连续低于阈值
                rec = np.nan
                post = np.arange(idx[-1] + 1, len(sc))
                below = sc[post] <= thr
                run = 0
                for j, ok in enumerate(below):
                    run = run + 1 if ok else 0
                    if run >= RECOVERY_CONFIRM:
                        rec = float(j - RECOVERY_CONFIRM + 1)
                        break
                rows.append({
                    "C": C, "policy": policy, "L": L, "seg_start": a,
                    "rho_w": L / WINDOW, "rho_m": L / (C * STRIDE),
                    "vus": vus,
                    "absorb_ratio": float(tail.mean() / (head.mean() + 1e-12)),
                    "tail_recall": float(np.mean(tail > thr)),
                    "pollution_seg": float(tr["pollution"][idx].mean()),
                    "span_start_pts": float(tr["span"][idx[0]]),
                    "span_end_pts": float(tr["span"][idx[-1]]),
                    "write_rate": tr["write_rate"],
                    "survival_mean": tr["survival_mean"],
                    "recovery_win": rec,
                })
    return rows


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    rows = []
    t0 = time.time()
    # v2：MOMENT latents + raw
    v2_suite = DATA / "synthetic" / "v2"
    v2_cache = DATA / "synthetic" / "v2_latents"
    files = sorted(v2_cache.glob("*.npz"))
    files = [f for f in files if "none_" not in f.stem.split("_s")[0] or True]
    files = [f for f in files if not f.stem.startswith(("none_none", "settle_none"))]
    if args.limit:
        files = files[:args.limit]
    for i, f in enumerate(files):
        s = np.load(v2_suite / f.name)
        labels, values = s["anomaly_label"], s["values"]
        d = np.load(f)
        lat, starts = d["lat"], d["starts"]
        reps = {"moment": (lat.mean(axis=1), starts)}
        rr, rs = raw_rep(values)
        reps["raw"] = (rr, rs)
        for rep_name, (rep, st) in reps.items():
            for r in eval_one(rep, st, labels, 1024, len(values)):
                r.update({"file": f.stem, "suite": "v2", "drift": str(s["drift"]),
                          "duration": str(s["duration"]), "seed": int(s["seed"]), "rep": rep_name})
                rows.append(r)
        if (i + 1) % 10 == 0 or args.limit:
            print(f"[R041] v2 {i+1}/{len(files)} ({time.time()-t0:.0f}s)", flush=True)
    # v4b：MOMENT latents + raw（L∈{1024,2048}，留出验证域）
    v4b_suite = DATA / "synthetic" / "v4b"
    v4b_cache = DATA / "synthetic" / "v4b_latents"
    files_b = sorted(v4b_cache.glob("*.npz"))
    if args.limit:
        files_b = files_b[:args.limit]
    for i, f in enumerate(files_b):
        s = np.load(v4b_suite / f.name)
        labels, values = s["b_label"], s["values"]
        d = np.load(f)
        lat, starts = d["lat"], d["starts"]
        reps = {"moment": (lat.mean(axis=1), starts)}
        rr, rs = raw_rep(values)
        reps["raw"] = (rr, rs)
        for rep_name, (rep, st) in reps.items():
            for r in eval_one(rep, st, labels, 768, len(values)):
                r.update({"file": f.stem, "suite": "v4b", "drift": "none",
                          "duration": f"L{int(s['dur'])}", "seed": int(s["seed"]), "rep": rep_name})
                rows.append(r)
        print(f"[R041] v4b {i+1}/{len(files_b)} ({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    out = ROOT / "legacy" / "results" / f"r041_p1_timescale{args.tag}.csv"
    df.to_csv(out, index=False)
    print(f"\n[R041] saved {out} ({time.time()-t0:.0f}s, {len(df)} rows)")
    g = df[df.policy == "rolling"].groupby(["rep", "C", "L"])
    print(g[["rho_m", "absorb_ratio", "tail_recall", "pollution_seg", "vus"]].mean().round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
