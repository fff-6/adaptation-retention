"""漂移监测 v0：潜空间滑窗 MMD（RBF 核）。

对窗口级潜表示流 (n_windows, d) 计算每步漂移分数：
当前窗口与近期 W 个历史窗口之间分布距离的 MMD。
返回逐窗口漂移分数流（可用于 AUC/延迟评测与记忆门控）。
"""
from __future__ import annotations

import numpy as np


def rbf_mmd(x: np.ndarray, y: np.ndarray, sigma: float | None = None) -> float:
    """RBF-MMD²（有偏估计，非负裁剪）。x,y: (n,d)/(m,d)。

    sigma 默认取 x 集合内非对角中位距离（经典启发式）——
    此前用三集合混合距离导致带宽过大、核全≈1、MMD² 为负成噪声（R008 AUC 0.19 的根因）。
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    def pair_dists(a, b):
        aa = np.einsum("ij,ij->i", a, a)
        bb = np.einsum("ij,ij->i", b, b)
        return aa[:, None] + bb[None, :] - 2 * a @ b.T

    dxy = pair_dists(x, y)
    dxx = pair_dists(x, x)
    dyy = pair_dists(y, y)
    if sigma is None:
        off = dxx[~np.eye(dxx.shape[0], dtype=bool)]
        sigma = float(np.median(np.sqrt(off[off > 0]))) if off.size else 1.0
        sigma = max(sigma, 1e-6)
    g = 1.0 / (2 * sigma ** 2)
    kxy = np.exp(-g * dxy).mean()
    kxx = np.exp(-g * dxx)
    np.fill_diagonal(kxx, 0.0)
    kyy = np.exp(-g * dyy)
    np.fill_diagonal(kyy, 0.0)
    return max(0.0, float(kxx.mean() + kyy.mean() - 2 * kxy))


def mmd_drift_stream(pooled: np.ndarray, window: int = 16) -> np.ndarray:
    """逐窗口 MMD 漂移分数流。

    pooled: (n_windows, d) 窗口级潜表示。第 t 步分数 = MMD(前 window 个窗口, 当前窗口)。
    前 window 步以 0 填充。
    """
    n = len(pooled)
    scores = np.zeros(n, dtype=float)
    for t in range(window, n):
        y = pooled[t:t + 1]
        x = pooled[t - window:t]
        scores[t] = rbf_mmd(x, y)
    return scores


def detect_events(scores: np.ndarray, baseline_quantile: float = 0.95,
                  baseline_end: int | None = None) -> np.ndarray:
    """把漂移分数流转为 0/1 漂移事件（阈值 = 基线区分数分位数）。"""
    if baseline_end is None:
        baseline_end = max(len(scores) // 4, 1)
    thr = float(np.quantile(scores[:baseline_end], baseline_quantile))
    return (scores > thr).astype(int)
