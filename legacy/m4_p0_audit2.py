"""R042 (P0-03 扩展): TSB-350 全配置两层泄漏审计。

在 R022 基础上扩展到 CODEX 清单配置（新 run ID，不覆盖历史结果）：
  static_knn        静态窗口 KNN（causal / oracle 记忆 × causal / symmetric 映射，完整 2×2）
  frozen_anchor     LOTDC S 配置（同 2×2）
  rolling_knn       无条件滚动记忆（causal 记忆 by construction；两映射）
  memstream_beta    MemStream 风格 β 门控写入（同 rolling + 写门控；两映射）
  raw_static_knn    原始窗口（逐窗 z-norm）静态 KNN（同 2×2）
  raw_rolling_knn   原始窗口滚动记忆（两映射）
  sliding_variance  点级基线（无窗口映射 → 映射层 N/A，本身因果）
  rolling_zscore    点级基线（同 N/A）

协议事实（与 research_audit.md 一致）：causal 记忆初始化 = 首个标注异常前已完成的
窗口（oracle-clean-prefix 假设）；窗口映射因果版 = 窗口结束后生效前向填充。
指标：VUS-PR（官方实现）+ 事件级检测延迟（阈值 = 校准区 95 分位，只用过去）。
输出：refine-logs/r042_p0_audit2_per_series.csv + r042_p0_audit2_summary.npz
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party" / "TSB-AD"))
from driftgate.lot_dc import LOTDC  # noqa: E402
from driftgate.scoring import latent_knn_score  # noqa: E402
from driftgate.latents import windows_to_pointwise, windows_to_pointwise_causal, sliding_windows  # noqa: E402
from driftgate.tsb import load_univariate, compute_metrics  # noqa: E402
from TSB_AD.utils.slidingWindows import find_length_rank  # noqa: E402
from TSB_AD.evaluation.basic_metrics import generate_curve  # noqa: E402


def vus_pr(score: np.ndarray, labels: np.ndarray, sw: int) -> float:
    """快速 VUS-PR：与 compute_metrics 同实现同参数（thre=250），跳过其余指标。"""
    return float(generate_curve(labels.astype(int), np.asarray(score, dtype=float).ravel(), sw, "opt", 250)[-1])

TSB_CACHE = Path(__import__("os").environ.get("ADRD_DATA", Path(__file__).resolve().parents[2] / "data")) / "tsbadu_latents"
WINDOW, STRIDE = 512, 32
MEM_CAP, K = 32, 5

S_BASE = dict(memory_size=32, alpha=0.0, freeze_memory=True, reset_on_event=True,
              use_residual=False, knn_mode="window", confirm_steps=16,
              adaptive_threshold=False, discount_mode="continuous")

WINDOW_CONFIGS = ("static_knn", "frozen_anchor", "rolling_knn", "memstream_beta",
                  "raw_static_knn", "raw_rolling_knn")
POINT_CONFIGS = ("sliding_variance", "rolling_zscore")


def knn(z: np.ndarray, mem: list[np.ndarray], k: int = K) -> float:
    if len(mem) < 1:
        return 0.0
    q = z / (np.linalg.norm(z) + 1e-12)
    m = np.asarray(mem)
    m = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-12)
    return float(np.sort(1.0 - q @ m.T)[min(k, len(m)) - 1])


def online_scores(pooled: np.ndarray, init_mem: np.ndarray, policy: str,
                  beta: float | None = None) -> np.ndarray:
    """causal 在线循环：mem 预填 init_mem，逐窗先评分后按 policy 写入。"""
    mem = list(init_mem[-MEM_CAP:])
    out = np.zeros(len(pooled))
    for t in range(len(pooled)):
        a = knn(pooled[t], mem)
        out[t] = a
        if policy == "rolling" or (policy == "beta" and beta is not None and a <= beta):
            mem.append(pooled[t])
            if len(mem) > MEM_CAP:
                mem.pop(0)
    return out


def raw_windows_znorm(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w, starts = sliding_windows(values, WINDOW, STRIDE)
    w = (w - w.mean(axis=1, keepdims=True)) / (w.std(axis=1, keepdims=True) + 1e-8)
    return w, starts


def point_baseline(values: np.ndarray, kind: str) -> np.ndarray:
    """因果点级分数：只用过去 W 点（不含当前点之前的历史统计）。"""
    n = len(values)
    out = np.zeros(n)
    cs = np.concatenate([[0.0], np.cumsum(values)])
    cs2 = np.concatenate([[0.0], np.cumsum(values ** 2)])
    p = np.arange(n)
    lo = np.maximum(0, p - WINDOW)
    cnt = (p - lo).astype(float)
    mean = (cs[p] - cs[lo]) / np.maximum(cnt, 1)
    var = (cs2[p] - cs2[lo]) / np.maximum(cnt, 1) - mean ** 2
    var = np.maximum(var, 0.0)
    if kind == "sliding_variance":
        out = var
    else:
        out = np.abs(values - mean) / (np.sqrt(var) + 1e-8)
    out[:WINDOW] = out[WINDOW]  # warm-up 回填（协议注明）
    return out


def detection_delay(pts: np.ndarray, labels: np.ndarray, calib_end: int = 1024) -> tuple[float, int]:
    """事件级检测延迟：阈值=校准区95分位；返回 (检出事件的平均首报警延迟, 未检出事件数)。"""
    thr = float(np.quantile(pts[:calib_end], 0.95))
    alarms = pts > thr
    idx = np.where(labels > 0)[0]
    if not len(idx):
        return float("nan"), 0
    bounds = np.where(np.diff(idx) > 1)[0]
    starts = np.concatenate([[0], bounds + 1])
    ends = np.concatenate([bounds, [len(idx) - 1]])
    delays, missed = [], 0
    for a, b in zip(starts, ends):
        seg = np.arange(idx[a], idx[b] + 1)
        hit = np.where(alarms[seg])[0]
        if len(hit):
            delays.append(int(hit[0]))
        else:
            missed += 1
    return (float(np.mean(delays)) if delays else float("nan")), missed


def eval_series(c: Path) -> dict:
    values, labels = load_univariate(c.stem + ".csv")
    d = np.load(c)
    lat, starts = d["lat"], d["starts"]
    pooled = lat.mean(axis=1)
    n = len(values)
    first_anom = int(np.argmax(labels > 0)) if labels.any() else n
    clean = (starts + WINDOW) <= min(first_anom, n)
    normal_all = np.array([i for i in range(len(starts))
                           if (starts[i] + WINDOW) <= n
                           and not (labels[starts[i]:starts[i] + WINDOW] > 0).any()], dtype=int)
    mem_causal = pooled[np.where(clean)[0]][-MEM_CAP:] if clean.any() else pooled[:MEM_CAP]
    mem_oracle = pooled[normal_all][-MEM_CAP:] if len(normal_all) else pooled[:MEM_CAP]
    sw = int(find_length_rank(values.reshape(-1, 1), rank=1))

    rows = {}

    def add(name, sc, mapping):
        pts = (windows_to_pointwise_causal(sc, starts, n, STRIDE, WINDOW) if mapping == "causal"
               else windows_to_pointwise(sc, starts, n, STRIDE, WINDOW))
        vus = vus_pr(pts, labels, sw)
        rows[(name, mapping)] = vus
        if mapping == "causal":
            dl, miss = detection_delay(pts, labels)
            rows[(name, "delay")] = dl
            rows[(name, "missed")] = miss

    # static_knn 2×2
    sc_c = latent_knn_score(pooled, mem_causal, k=K)
    sc_o = latent_knn_score(pooled, mem_oracle, k=K)
    add("static_knn", sc_c, "causal"); add("static_knn", sc_c, "symmetric")
    add("static_knn_oracle", sc_o, "causal"); add("static_knn_oracle", sc_o, "symmetric")
    # frozen_anchor 2×2（LOTDC S，记忆预填后冻结）
    for tag, mi in (("frozen_anchor", np.where(clean)[0]), ("frozen_anchor_oracle", normal_all)):
        det = LOTDC(**S_BASE)
        if len(mi):
            det.memory = list(pooled[mi][-det.memory_size:])
            det.patch_memory = lat[mi].reshape(-1, lat.shape[-1])[-det.patch_cap:]
        sc = det.run(lat)["anomaly_scores"]
        add(tag, sc, "causal"); add(tag, sc, "symmetric")
    # rolling / memstream（causal by construction）
    sc_r = online_scores(pooled, mem_causal, "rolling")
    add("rolling_knn", sc_r, "causal"); add("rolling_knn", sc_r, "symmetric")
    pre = np.array([knn(pooled[t], list(mem_causal)) for t in np.where(clean)[0]]) if clean.any() else np.array([1.0])
    beta = float(np.median(pre)) * 2.0
    sc_b = online_scores(pooled, mem_causal, "beta", beta)
    add("memstream_beta", sc_b, "causal"); add("memstream_beta", sc_b, "symmetric")
    # raw 窗口表示
    rw, rw_starts = raw_windows_znorm(values)
    rw_clean = (rw_starts + WINDOW) <= min(first_anom, n)
    rw_mem = rw[np.where(rw_clean)[0]][-MEM_CAP:] if rw_clean.any() else rw[:MEM_CAP]
    rw_normal = np.array([i for i in range(len(rw_starts))
                          if (rw_starts[i] + WINDOW) <= n
                          and not (labels[rw_starts[i]:rw_starts[i] + WINDOW] > 0).any()], dtype=int)
    rw_mem_o = rw[rw_normal][-MEM_CAP:] if len(rw_normal) else rw[:MEM_CAP]
    sc_rc = latent_knn_score(rw, rw_mem, k=K)
    sc_ro = latent_knn_score(rw, rw_mem_o, k=K)
    add("raw_static_knn", sc_rc, "causal"); add("raw_static_knn", sc_rc, "symmetric")
    add("raw_static_knn_oracle", sc_ro, "causal"); add("raw_static_knn_oracle", sc_ro, "symmetric")
    sc_rr = online_scores(rw, rw_mem, "rolling")
    add("raw_rolling_knn", sc_rr, "causal"); add("raw_rolling_knn", sc_rr, "symmetric")
    # 点级基线（映射 N/A，本身因果）
    for kind in POINT_CONFIGS:
        pts = point_baseline(values, kind)
        rows[(kind, "pointwise")] = vus_pr(pts, labels, sw)
        dl, miss = detection_delay(pts, labels)
        rows[(kind, "delay")] = dl
        rows[(kind, "missed")] = miss
    rows[("meta", "sw")] = sw
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 条（smoke test）")
    ap.add_argument("--tag", default="", help="输出文件后缀（smoke 用，避免覆盖正式结果）")
    args = ap.parse_args()
    files = sorted(TSB_CACHE.glob("*.npz"))
    if args.limit:
        files = files[:args.limit]
    out = Path(__file__).resolve().parents[2] / "legacy" / "results" / f"r042_p0_audit2_per_series{args.tag}.csv"
    rows_all = []
    if out.exists() and not args.limit:
        old = pd.read_csv(out)
        rows_all = old.to_dict("records")
        done = set(old["file"])
        files = [c for c in files if c.stem not in done]
        print(f"[R042] resume: {len(done)} done, {len(files)} remaining", flush=True)
    t0 = time.time()
    for i, c in enumerate(files):
        r = eval_series(c)
        row = {"file": c.stem}
        for (name, key), v in r.items():
            row[f"{name}__{key}"] = v
        rows_all.append(row)
        if (i + 1) % 10 == 0 or args.limit:
            pd.DataFrame(rows_all).to_csv(out, index=False)
            print(f"[R042] +{i+1}/{len(files)} ({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows_all)
    df.to_csv(out, index=False)
    print(f"[R042] saved {out} ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
