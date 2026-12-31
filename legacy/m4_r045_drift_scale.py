"""R045 (P1-02 第二轮·可选): 漂移时间尺度 ρ_d = D/(C·s)。

套件 v7（40 条）：settle 漂移迁移长度 D ∈ {0,128,512,1024} × {pure, anom} × 5 seeds。
表示：raw / stats（无 CUDA，沿用 R040/R043 口径）。
策略：static vs rolling；C=32，k=5（与主文一致）。
指标：
  pure 变体：漂移后 FPR（迁移结束后正常区，阈值=前缀 95 分位）、恢复时间
    （漂移起点后首个连续 4 窗低于阈值的窗口数，删失记录）；
  anom 变体：同 + 段尾部召回、VUS-PR（快速路径）。
判据（冻结于本脚本）：
  D1：rolling 的漂移后 FPR 随 D 增大而下降（突变最难，渐进更易吸收）；
  D2：static 在所有 D 上 FPR ≥ rolling（对照漂移适应的收益方向）；
  D3：anom 变体中 rolling 的尾部召回损失 ≤0.2（适应收益不以检测崩塌为代价的场景边界）。
输出：refine-logs/r045_p1_drift_scale.csv（断点）+ 汇总打印。
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party" / "TSB-AD"))
from driftgate.latents import windows_to_pointwise  # noqa: E402
from TSB_AD.evaluation.basic_metrics import generate_curve  # noqa: E402

SUITE = Path(__file__).resolve().parents[1] / "data" / "synthetic" / "v7"
WINDOW, STRIDE, N_POINTS = 512, 32, 4096
C, K = 32, 5
BASELINE = 1024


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
    n_base = 16
    mu, sd = feats[:n_base].mean(axis=0), feats[:n_base].std(axis=0)
    return {"raw": zw, "stats": (feats - mu) / (sd + 1e-12)}


def knn(z: np.ndarray, mem: list[np.ndarray], k: int = K) -> float:
    if len(mem) < 1:
        return 0.0
    q = z / (np.linalg.norm(z) + 1e-12)
    m = np.asarray(mem)
    m = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-12)
    return float(np.sort(1.0 - q @ m.T)[min(k, len(m)) - 1])


def eval_series(f: Path) -> list[dict]:
    s = np.load(f)
    values, labels = s["values"], s["anomaly_label"]
    trans = int(s["trans"])
    drift_end = BASELINE + trans
    starts = np.arange((len(values) - WINDOW) // STRIDE + 1) * STRIDE
    rows = []
    seg_idx = None
    if labels.any():
        seg = np.where(labels > 0)[0]
        a, b = int(seg[0]), int(seg[-1])
        seg_pts = np.arange(a, b + 1)
        seg_idx = np.array([i for i, st in enumerate(starts)
                            if np.intersect1d(np.arange(st, st + WINDOW), seg_pts).size > 0])
    # 漂移后正常窗口（迁移结束后 +8 窗起，且非异常）
    post = np.array([i for i, st in enumerate(starts)
                     if st >= drift_end + 8 * STRIDE and not labels[st:st + WINDOW].any()])
    for rep_name, rep in build_reps(values).items():
        mem_idx = np.where(starts + WINDOW <= BASELINE)[0]
        mem0 = list(rep[mem_idx][-C:])
        calib = np.array([knn(rep[t], mem0) for t in mem_idx])
        thr = float(np.quantile(calib, 0.95)) + 1e-12
        for policy in ("static", "rolling"):
            mem = list(mem0)
            sc = np.zeros(len(rep))
            for t in range(len(rep)):
                sc[t] = knn(rep[t], mem)
                if policy == "rolling":
                    mem.append(rep[t])
                    if len(mem) > C:
                        mem.pop(0)
            # 漂移后 FPR（异常段排除）
            fpr = float(np.mean(sc[post] > thr)) if len(post) else np.nan
            # 恢复时间：漂移起点（窗口索引）后首个连续 4 窗 <= thr
            t0 = int(np.searchsorted(starts, BASELINE))
            rec = np.nan
            run = 0
            for t in range(t0, len(sc)):
                run = run + 1 if sc[t] <= thr else 0
                if run >= 4:
                    rec = float(t - t0 - 3)
                    break
            row = {"file": f.stem, "D": trans, "variant": str(s["variant"]),
                   "seed": int(s["seed"]), "rep": rep_name, "policy": policy,
                   "rho_d": trans / (C * STRIDE), "post_fpr": fpr, "recovery_win": rec}
            if seg_idx is not None and len(seg_idx) >= 2:
                half = max(len(seg_idx) // 2, 1)
                pts = windows_to_pointwise(sc, starts, N_POINTS, STRIDE, WINDOW)
                row["vus"] = vus_pr(labels, pts)
                row["tail_recall"] = float(np.mean(sc[seg_idx[half:]] > thr))
            rows.append(row)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    files = sorted(SUITE.glob("*.npz"))
    if args.limit:
        files = files[:args.limit]
    out = Path(__file__).resolve().parents[2] / "legacy" / "results" / f"r045_p1_drift_scale{args.tag}.csv"
    rows = []
    if out.exists() and not args.limit:
        old = pd.read_csv(out)
        rows = old.to_dict("records")
        done = set(old["file"])
        files = [f for f in files if f.stem not in done]
        print(f"[R045] resume: {len(done)} done", flush=True)
    t0 = time.time()
    for i, f in enumerate(files):
        rows.extend(eval_series(f))
        if (i + 1) % 5 == 0 or args.limit:
            pd.DataFrame(rows).to_csv(out, index=False)
            print(f"[R045] +{i+1}/{len(files)} ({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"\n[R045] saved {out} ({time.time()-t0:.0f}s, {len(df)} rows)")
    g = df.groupby(["variant", "rep", "policy", "D"])[["post_fpr", "recovery_win", "tail_recall", "vus"]].mean().round(3)
    print(g.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
