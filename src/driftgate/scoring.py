"""打分模块 v0：静态潜在 KNN（One-Liners 复现）与 LOT-DC 双通道输运打分骨架。

约定：
- latents: (n_windows, d) 冻结 TSFM patch 潜表示（每窗口先按 regime 统计量归一化）
- 记忆库：正常 regime 的原型集合（窗口级 latent 均值或 patch 级）
- 在线滑窗：每来一个窗口，先与最近历史做输运分解，再更新漂移/异常双通道分数
"""
from __future__ import annotations

import numpy as np

try:
    import ot  # POT
    _HAS_POT = True
except ImportError:
    _HAS_POT = False


def l2_normalize_rows(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + eps)


def latent_knn_score(latents: np.ndarray, memory: np.ndarray, k: int = 5) -> np.ndarray:
    """静态潜在 KNN 异常分（One-Liners 补救基线）。

    对每个窗口 latent，取与记忆库中第 k 近邻的距离为异常分。
    latents/memory 均为 (n, d)，内部做行归一化（防 z-norm 坍缩的关键：归一化在 latent 上）。
    """
    q = l2_normalize_rows(latents)
    m = l2_normalize_rows(memory)
    # 余弦相似度 → 距离（1 - cos），等价于归一化欧氏距离的平方/2
    sim = q @ m.T  # (n, |mem|)
    topk = np.sort(1.0 - sim, axis=1)[:, k - 1] if m.shape[0] > k else np.sort(1.0 - sim, axis=1)[:, -1]
    return topk


def _sliced_wasserstein(x: np.ndarray, y: np.ndarray, n_proj: int = 50, seed: int = 0) -> float:
    """一维切片 Wasserstein-2 距离均值。x,y: (n,d)。"""
    rng = np.random.default_rng(seed)
    d = x.shape[1]
    total = 0.0
    for _ in range(n_proj):
        theta = rng.normal(size=d)
        theta /= np.linalg.norm(theta) + 1e-12
        px, py = x @ theta, y @ theta
        total += float(np.mean(np.abs(np.sort(px) - np.sort(py)) ** 2))
    return total / n_proj


def lot_dc_score(src: np.ndarray, tgt: np.ndarray, n_proj: int = 50, seed: int = 0) -> dict:
    """LOT-DC v0：源分布(上一 regime 正常窗) → 目标分布(当前窗) 的输运分解。

    src/tgt: (n_windows, d) 潜表示（patch 级或窗口级均值）。
    返回:
      drift_score   = 切片 Wasserstein 输运代价（分布整体移动了多少）
      anomaly_score = 输运残差：目标样本到"输运后的源分布"的距离（输运解释不掉的部分）
    """
    if not _HAS_POT:
        raise ImportError("POT (ot) 未安装")
    src = np.asarray(src, dtype=float)
    tgt = np.asarray(tgt, dtype=float)
    n, d = src.shape
    m = tgt.shape[0]
    # 熵正则 Sinkhorn 输运计划（源→目标）
    a, b = np.ones(n) / n, np.ones(m) / m
    M = ot.dist(src, tgt)
    M /= M.max() + 1e-12
    plan = ot.sinkhorn(a, b, M, reg=0.05)
    # 输运代价（drift）
    drift = float((plan * M).sum())
    # 输运残差：把源经重心映射"搬"到目标空间后，目标样本到搬运点的平均距离
    transported = (plan @ tgt) / np.clip(plan.sum(axis=1, keepdims=True), 1e-9, None)  # (n,d)
    residual = np.mean([np.linalg.norm(tgt[j] - transported[np.argmin(np.linalg.norm(src - tgt[j], axis=1))])
                        for j in range(m)])
    return {"drift_score": drift, "anomaly_score": residual}
