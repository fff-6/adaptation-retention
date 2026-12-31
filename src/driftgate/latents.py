"""冻结 TSFM 潜表示批量提取（8GB 友好）。"""
from __future__ import annotations

import numpy as np
import torch


def sliding_windows(values: np.ndarray, window: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
    """滑窗切分。返回 (windows (n, window), starts (n,))。末尾不足一窗丢弃。"""
    n = (len(values) - window) // stride + 1
    if n < 1:
        raise ValueError("序列长度不足一个窗口")
    idx = np.arange(n)[:, None] * stride + np.arange(window)[None, :]
    return values[idx], (np.arange(n) * stride)


def extract_latents(model, values: np.ndarray, window: int = 512, stride: int = 32,
                    batch_size: int = 64, device: str = "cuda",
                    max_windows: int = 600) -> tuple[np.ndarray, np.ndarray]:
    """批量提取 patch 级潜表示。

    返回 (latents (n, n_patches, d), starts (n,))。
    输入做实例归一化（momentfm 内部 normalizer 会再做 norm，这里仅保证数值稳定）。
    max_windows：窗口数封顶（长序列自适应加大步长，防止潜表示矩阵撑爆内存）。
    """
    n_win = (len(values) - window) // stride + 1
    if n_win > max_windows:
        stride = max(1, (len(values) - window) // max_windows)
    windows, starts = sliding_windows(values, window, stride)
    x = (windows - windows.mean(axis=1, keepdims=True)) / (windows.std(axis=1, keepdims=True) + 1e-8)
    outs = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            batch = torch.tensor(x[i:i + batch_size], dtype=torch.float32).unsqueeze(1).to(device)
            lat = model.embed(x_enc=batch, reduction="none").embeddings  # (b, 1, n_patches, d)
            outs.append(lat[:, 0].cpu().numpy())  # (b, n_patches, d)
    latents = np.concatenate(outs, axis=0)
    del outs, x, windows, batch
    return latents, starts


def windows_to_pointwise(scores: np.ndarray, starts: np.ndarray, n_points: int, stride: int,
                         window: int) -> np.ndarray:
    """窗口级分数 → 逐点分数（离线对称口径：窗口内回填 + 重叠平均 + 首尾补边）。

    注意：此映射泄漏 ±window 点未来信息，仅用于离线评测（与官方排行榜口径一致）；
    在线主张必须用 windows_to_pointwise_causal。
    """
    out = np.zeros(n_points, dtype=float)
    counts = np.zeros(n_points, dtype=int)
    for s, v in zip(starts, scores):
        out[s:s + window] += v
        counts[s:s + window] += 1
    mask = counts > 0
    out[mask] /= counts[mask]
    # 未覆盖区用最近值填充
    if not mask.all():
        idx = np.where(mask)[0]
        out = np.interp(np.arange(n_points), idx, out[idx])
    return out


def windows_to_pointwise_causal(scores: np.ndarray, starts: np.ndarray, n_points: int,
                                stride: int, window: int) -> np.ndarray:
    """窗口级分数 → 逐点分数（因果口径：窗口结束后才生效，前向填充）。

    点 p 的分数 = 最近一个已完整结束的窗口（start+window <= p）的分数；
    首 window 点无已结束窗口，用第一个可用分数回填（warmup 区）。延迟 = window 点。
    """
    out = np.full(n_points, np.nan, dtype=float)
    for s, v in zip(starts, scores):
        end = s + window
        if end <= n_points:
            out[end:end + stride] = v
    idx = np.where(~np.isnan(out))[0]
    if len(idx) == 0:
        return np.zeros(n_points, dtype=float)
    if idx[0] > 0:
        out[:idx[0]] = out[idx[0]]
    return np.interp(np.arange(n_points), idx, out[idx])


def windows_to_pointwise_causal_hold(scores: np.ndarray, starts: np.ndarray, n_points: int,
                                     stride: int, window: int) -> np.ndarray:
    """修正版因果映射（v2, 2026-12-07）：b_i = a_{t*(i)}，t*(i)=max{t: u_t+W <= i}。

    与 windows_to_pointwise_causal 的差异（Check D 修复）：
    - 有效流式区不再用 np.interp 对两个可用时刻之间的空隙线性插值；每个窗口分数
      保持（hold）到下一个窗口分数可用之前（与 Eq.(2) 一致）。
    - 正确处理 variable effective stride 与 stride > W（空隙区保持最近已完成窗口分数）。
    - 序列末端保持最后一个可用分数；warm-up 区 [0, eta_first) 保留原常数回填约定
      （用第一个可用窗口的分数）。
    - stride 参数保留签名兼容，不再用作覆盖跨度；加入 len(scores)==len(starts) 断言。
    """
    starts = np.asarray(starts, dtype=np.int64)
    scores = np.asarray(scores, dtype=float).ravel()
    if len(scores) == 0:
        return np.zeros(n_points, dtype=float)
    assert len(scores) == len(starts), "len(scores) != len(starts)"
    eta = starts + window
    avail = eta <= (n_points - 1)
    if not avail.any():
        return np.zeros(n_points, dtype=float)
    eta_a, a_a = eta[avail], scores[avail]
    order = np.argsort(eta_a, kind="stable")
    eta_s, a_s = eta_a[order], a_a[order]
    first_eta = eta_s[0]
    t_star = np.searchsorted(eta_s, np.arange(first_eta, n_points), side="right") - 1
    out = np.empty(n_points, dtype=float)
    out[:first_eta] = a_s[0]          # warm-up 常数回填（原约定保留）
    out[first_eta:] = a_s[t_star]     # 最近已完成窗口的分数，保持到下一窗口可用
    return out
