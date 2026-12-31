"""合成漂移套件 v0 —— 按 Frequency Matters 频谱协议生成三类漂移。

三族漂移：
  (a) spectral shift: 主导频率从"低频已见带"逐步移到"高频未见带"（预训练覆盖之外的频段）
  (b) regime shift: 均值/方差阶跃（含一次快速迁移与一次缓慢迁移）
  (c) pure drift: 无注入异常（用于漂移-异常解耦的判别场；ground truth 中 anomaly 全 0）

每条序列固定长度 4096，前 1024 为无漂移基线，其后按 family 施加漂移。
异常注入（a/b 族）：随机位置的点异常（幅度 6-8σ）与 2 段短序列异常（长度 8-16），
位置与标签由 seed 决定，可复现。
返回 dict: values, anomaly_label, drift_active(漂移活跃区间 0/1), family, intensity, seed
"""
from __future__ import annotations

import numpy as np
from pathlib import Path

LEN = 4096
BASELINE = 1024
BASE_FREQ = 1 / 64.0          # 低频主导（"已见带"）
SHIFT_FREQ = 1 / 7.0          # 高频（"未见带"）
FAMILIES = ("spectral", "regime", "pure", "spectral_settle", "pure_settle")
INTENSITIES = (0.5, 1.0, 2.0)


def _base_signal(n: int, seed: int, freq: float = BASE_FREQ) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    x = np.sin(2 * np.pi * freq * t) + 0.5 * np.sin(2 * np.pi * freq * 3 * t)
    x += 0.05 * rng.normal(size=n)
    return x


def _spectral_shift(n: int, seed: int, intensity: float) -> tuple[np.ndarray, np.ndarray]:
    """主导频率从 BASE_FREQ 线性过渡到 SHIFT_FREQ（chirp 式）。"""
    t = np.arange(n)
    rng = np.random.default_rng(seed + 1)
    # 过渡区间 [BASELINE, n)，瞬时频率线性插值，相位积分
    freq = np.empty(n)
    freq[:BASELINE] = BASE_FREQ
    span = n - BASELINE
    frac = np.clip((t[BASELINE:] - BASELINE) / span, 0, 1) ** intensity
    freq[BASELINE:] = BASE_FREQ + (SHIFT_FREQ - BASE_FREQ) * frac
    phase = 2 * np.pi * np.cumsum(freq)
    x = np.sin(phase) + 0.5 * np.sin(3 * phase)
    x += 0.05 * rng.normal(size=n)
    drift = (t >= BASELINE).astype(int)
    return x, drift


def _regime_shift(n: int, seed: int, intensity: float) -> tuple[np.ndarray, np.ndarray]:
    """均值/方差阶跃：一次快速迁移（t=2048）+ 一次缓慢线性迁移（t=3072 起）。"""
    rng = np.random.default_rng(seed + 2)
    t = np.arange(n)
    x = _base_signal(n, seed)
    drift = np.zeros(n, dtype=int)
    mu_step = 1.5 * intensity
    sigma_gain = 1.0 + 1.5 * intensity
    x[2048:] += mu_step
    x[2048:] *= 1.0 + 0.3 * intensity  # 方差随强度放大
    drift[2048:] = 1
    slow = t[3072:] - 3072
    x[3072:] += 0.002 * intensity * slow
    drift[3072:] = 1
    return x, drift


def _pure_drift(n: int, seed: int, intensity: float) -> tuple[np.ndarray, np.ndarray]:
    """无异常的纯漂移：spectral + regime 混合，label 全 0。"""
    x1, d1 = _spectral_shift(n, seed, intensity)
    x2, d2 = _regime_shift(n, seed, intensity)
    x = (x1 + 0.6 * x2) / 1.6
    drift = ((d1 + d2) > 0).astype(int)
    return x, drift


def _spectral_settle(n: int, seed: int, intensity: float) -> tuple[np.ndarray, np.ndarray]:
    """频谱 regime shift（漂移文献标准定义）：频率在过渡段内迁移，随后稳定在新频率。"""
    rng = np.random.default_rng(seed + 3)
    t = np.arange(n)
    trans_len = int(768 / intensity)  # 强度越大过渡越短越陡
    trans_len = int(np.clip(trans_len, 256, 1536))
    t_end = BASELINE + trans_len
    freq = np.full(n, BASE_FREQ)
    frac = np.clip((t[BASELINE:t_end] - BASELINE) / trans_len, 0, 1)
    freq[BASELINE:t_end] = BASE_FREQ + (SHIFT_FREQ - BASE_FREQ) * frac
    freq[t_end:] = SHIFT_FREQ
    phase = 2 * np.pi * np.cumsum(freq)
    x = np.sin(phase) + 0.5 * np.sin(3 * phase)
    x += 0.05 * rng.normal(size=n)
    drift = (t >= BASELINE).astype(int)
    return x, drift


def _pure_settle(n: int, seed: int, intensity: float) -> tuple[np.ndarray, np.ndarray]:
    """无异常的纯 settling 漂移：频谱 regime shift + 均值阶跃，迁移后完全稳定。"""
    x1, d1 = _spectral_settle(n, seed, intensity)
    x2, d2 = _regime_shift(n, seed, intensity)
    x = (x1 + 0.6 * x2) / 1.6
    drift = ((d1 + d2) > 0).astype(int)
    return x, drift


def _inject_anomalies(x: np.ndarray, seed: int) -> np.ndarray:
    """注入 5 个点异常（6-8σ）+ 2 段序列异常；约一半在基线区（漂移前）、一半在漂移区，
    保证 VUS 对比公平（避免"漂移误报恰好命中漂移区异常"的基准偏差）。返回 0/1 标签。"""
    rng = np.random.default_rng(seed + 100)
    label = np.zeros(len(x), dtype=int)
    sigma = np.std(x[:BASELINE]) + 1e-8
    pts_base = rng.integers(50, BASELINE - 50, size=2)
    pts_drift = rng.integers(BASELINE + 50, len(x) - 50, size=3)
    for p in list(pts_base) + list(pts_drift):
        x[p] += (6 + 2 * rng.random()) * sigma
        label[p] = 1
    for region in (0, 1):
        lo = 50 if region == 0 else BASELINE + 50
        hi = BASELINE - 100 if region == 0 else len(x) - 100
        s = int(rng.integers(lo, hi))
        l = int(rng.integers(8, 16))
        x[s:s + l] += (5 + 2 * rng.random()) * sigma
        label[s:s + l] = 1
    return label


def generate_series(family: str, intensity: float, seed: int) -> dict:
    assert family in FAMILIES, family
    if family == "spectral":
        x, drift = _spectral_shift(LEN, seed, intensity)
    elif family == "regime":
        x, drift = _regime_shift(LEN, seed, intensity)
    elif family == "spectral_settle":
        x, drift = _spectral_settle(LEN, seed, intensity)
    elif family == "pure_settle":
        x, drift = _pure_settle(LEN, seed, intensity)
    else:
        x, drift = _pure_drift(LEN, seed, intensity)
    label = np.zeros(LEN, dtype=int) if family.startswith("pure") else _inject_anomalies(x, seed)
    return {"values": x, "anomaly_label": label, "drift_active": drift,
            "family": family, "intensity": float(intensity), "seed": int(seed)}


def generate_suite(out_dir: Path, per_group: int = 5, seed_start: int = 0) -> list[Path]:
    """v0 套件：3 族 × 3 强度 × per_group 条 → npz 文件。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fam in FAMILIES:
        for it in INTENSITIES:
            for k in range(per_group):
                seed = seed_start + len(paths)
                d = generate_series(fam, it, seed)
                p = out_dir / f"{fam}_i{it}_s{seed:03d}.npz"
                np.savez_compressed(p, **{k: v for k, v in d.items() if isinstance(v, np.ndarray)},
                                    family=fam, intensity=float(it), seed=seed)
                paths.append(p)
    return paths


# ---------------- v2：2×2 受控套件（异常时长 × 漂移有无） ----------------
# 设计：基线区（前 1024 点）完全干净 → 统一预填不依赖标签；全部异常注入在 t>1024，
# 位置跨 drift 族固定，保证 cell 间可比。序列异常段时长由 duration 独立控制。

DURATIONS = ("none", "short", "l64", "l256", "l512")
DRIFTS_V2 = ("none", "settle")
_DUR_LEN = {"short": (8, 16), "l64": (64, 64), "l256": (256, 256), "l512": (512, 512)}


def _none_drift(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """无漂移背景：基线信号全程延续（统计性质恒定）。"""
    x = _base_signal(n, seed)
    return x, np.zeros(n, dtype=int)


def _settle_drift(n: int, seed: int, intensity: float) -> tuple[np.ndarray, np.ndarray]:
    """settle 漂移：频谱 regime shift + 均值阶跃混合，迁移后完全稳定（与 _pure_settle 同混合）。"""
    x1, d1 = _spectral_settle(n, seed, intensity)
    x2, d2 = _regime_shift(n, seed, intensity)
    x = (x1 + 0.6 * x2) / 1.6
    drift = ((d1 + d2) > 0).astype(int)
    return x, drift


def _inject_anomalies_v2(x: np.ndarray, seed: int, duration: str) -> np.ndarray:
    """受控时长注入：4 个点异常（6-8σ）+ 2 段序列异常（3σ 持续偏移，时长=duration）。

    位置跨 drift 族固定且全部在 t>1024（基线区保持干净）：
    点异常 2 个 ∈ [1100, 1500)、2 个 ∈ [2500, 3900)；段1 起点 ∈ [1600, 2000]，段2 起点 ∈ [3000, 3996-L]。
    """
    rng = np.random.default_rng(seed + 100)
    label = np.zeros(len(x), dtype=int)
    sigma = np.std(x[:BASELINE]) + 1e-8
    pts_a = rng.integers(1100, 1500, size=2)
    pts_b = rng.integers(2500, 3900, size=2)
    for p in list(pts_a) + list(pts_b):
        x[p] += (6 + 2 * rng.random()) * sigma
        label[p] = 1
    lo, hi = _DUR_LEN[duration]
    L = int(rng.integers(lo, hi + 1))
    for (s_lo, s_hi) in ((1100, 2001 - L), (3000, 3997 - L)):
        s = int(rng.integers(s_lo, s_hi))
        x[s:s + L] += 3.0 * sigma + 0.5 * sigma * rng.normal(size=L)
        label[s:s + L] = 1
    return label


def generate_series_v2(drift: str, duration: str, seed: int) -> dict:
    assert drift in DRIFTS_V2 and duration in DURATIONS
    if drift == "settle":
        x, d = _settle_drift(LEN, seed, 1.0)
    else:
        x, d = _none_drift(LEN, seed)
    label = np.zeros(LEN, dtype=int) if duration == "none" else _inject_anomalies_v2(x, seed, duration)
    return {"values": x, "anomaly_label": label, "drift_active": d,
            "drift": drift, "duration": duration, "intensity": 1.0, "seed": int(seed)}


def generate_suite_v2(out_dir: Path, per_group: int = 5, seed_start: int = 0) -> list[Path]:
    """v2 套件：{none, settle} × {none, short, l64, l256, l512} × per_group 条 → npz。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for dr in DRIFTS_V2:
        for dur in DURATIONS:
            for k in range(per_group):
                seed = seed_start + len(paths)
                d = generate_series_v2(dr, dur, seed)
                p = out_dir / f"{dr}_{dur}_s{seed:03d}.npz"
                np.savez_compressed(p, **{k: v for k, v in d.items() if isinstance(v, np.ndarray)},
                                    drift=dr, duration=dur, intensity=1.0, seed=seed)
                paths.append(p)
    return paths


# ---------------- v3：同流多指标套件（异常位置 分离/重叠） ----------------
# 每条流同时含：干净基线区 + 正常漂移区间（settle 族）+ 异常段。
# position: "pre"（异常段完全在漂移开始前结束，与漂移区间分离）
#           "post"（异常段在漂移活跃期内，与漂移区间重叠）
# pre 位置仅 short/l256（l512 放不进 1024 前的干净区间）；post 位置 short/l256/l512。
# 预填规则：v3 统一用 starts+512 <= 768 的前 8 窗（pre 段注入 [768, 1024] 外）。

POSITIONS = ("pre", "post")
V3_PREFILL_END = 768


def _inject_anomalies_v3(x: np.ndarray, seed: int, duration: str, position: str) -> np.ndarray:
    """v3 注入：2 个点异常（6-8σ）+ 1 段序列异常（3σ 持续偏移，时长=duration）。

    pre:  点异常 [100, 700)、段起点 ∈ [768, 1024-L]（漂移前，分离）；
    post: 点异常 [1800, 3900)、段起点 ∈ [1800, 3997-L]（漂移后，重叠）。
    """
    rng = np.random.default_rng(seed + 100)
    label = np.zeros(len(x), dtype=int)
    sigma = np.std(x[:BASELINE]) + 1e-8
    if position == "pre":
        pts = rng.integers(768, 1024, size=2)
        lo, hi = _DUR_LEN[duration]
        L = int(rng.integers(lo, hi + 1))
        s = int(rng.integers(768, max(769, 1024 - L)))
    else:
        pts = rng.integers(1800, 3900, size=2)
        lo, hi = _DUR_LEN[duration]
        L = int(rng.integers(lo, hi + 1))
        s = int(rng.integers(1800, max(1801, 3997 - L)))
    for p in pts:
        x[p] += (6 + 2 * rng.random()) * sigma
        label[p] = 1
    x[s:s + L] += 3.0 * sigma + 0.5 * sigma * rng.normal(size=L)
    label[s:s + L] = 1
    return label


def generate_series_v3(drift: str, duration: str, position: str, seed: int) -> dict:
    assert drift in DRIFTS_V2 and duration in DURATIONS and position in POSITIONS
    if drift == "settle":
        x, d = _settle_drift(LEN, seed, 1.0)
    else:
        x, d = _none_drift(LEN, seed)
    label = (np.zeros(LEN, dtype=int) if duration == "none"
             else _inject_anomalies_v3(x, seed, duration, position))
    return {"values": x, "anomaly_label": label, "drift_active": d,
            "drift": drift, "duration": duration, "position": position,
            "intensity": 1.0, "seed": int(seed)}


def generate_suite_v3(out_dir: Path, per_group: int = 5, seed_start: int = 0) -> list[Path]:
    """v3 套件：{none, settle} × {short, l256, l512} × {pre, post}（pre 仅 short/l256）
    × per_group 条 → npz。共 2 × 5 × 5 = 50 条。"""
    cells = [("short", "pre"), ("l256", "pre"), ("short", "post"), ("l256", "post"), ("l512", "post")]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for dr in DRIFTS_V2:
        for dur, pos in cells:
            for k in range(per_group):
                seed = seed_start + len(paths)
                d = generate_series_v3(dr, dur, pos, seed)
                p = out_dir / f"{dr}_{dur}_{pos}_s{seed:03d}.npz"
                np.savez_compressed(p, **{k: v for k, v in d.items() if isinstance(v, np.ndarray)},
                                    drift=dr, duration=dur, position=pos,
                                    intensity=1.0, seed=seed)
                paths.append(p)
    return paths


# ---------------- v4a：同观测不同语义匹配对（第 2 周识别边界实验） ----------------
# 设计：A/B 序列在前缀 [0, T_match) 逐点相同；变化发生在 t=1024（P→Q，阶跃或渐变）。
#   A 语义：正常工况切换，Q 保持到序列末（标签全 0）；
#   B 语义：持续故障，t=1024 起标签 1，且故障在 t=1024+L 处恢复（Q→P）。
# A/B 在 [0, 1024+L) 完全相同 → 该窗口内任何纯观测算法无法区分二者；
# 匹配前缀 T_match ≥ 1024+L 时决策压力完全落在"不可区分区"内。
# 可识别性缺口 = 零信息策略在 A 上误报与 B 上召回之间不可兼顾度的函数。

MATCH_SHAPES = ("step", "ramp64")
MATCH_DURS = (256, 1024)
MATCH_T = (1024, 2048)


def _matched_pair(n: int, seed: int, shape: str, dur: int, snr: float) -> tuple[np.ndarray, np.ndarray]:
    """返回 (x, b_label)。x 为 A/B 共享信号；b_label 为 B 语义的异常标签。

    信号：基线（BASE_FREQ 正弦 + 噪声，幅度 1）→ t=1024 起变化到 Q（均值上移 shift=3σ）
    → B 在 1024+dur 恢复基线。shape: step（瞬时）/ ramp64（64 点线性渐变）。
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    base = np.sin(2 * np.pi * BASE_FREQ * t) + 0.5 * np.sin(2 * np.pi * BASE_FREQ * 3 * t)
    x = base + 0.05 * rng.normal(size=n)
    sigma = float(np.std(x[:BASELINE])) + 1e-8
    shift = 3.0 * sigma / snr
    if shape == "step":
        x[1024:1024 + dur] += shift
    else:
        ramp = np.linspace(0, shift, 64)
        x[1024:1024 + 64] += ramp
        x[1024 + 64:1024 + dur] += shift
    b_label = np.zeros(n, dtype=int)
    b_label[1024:1024 + dur] = 1
    return x, b_label


def generate_suite_v4a(out_dir: Path, per_group: int = 5, seed_start: int = 0) -> list[Path]:
    """v4a 匹配对套件：{step, ramp64} × {256, 1024} × {T_match 1024, 2048} × 5 seeds。
    每文件含共享信号 values、B 语义标签、T_match 参数。A 语义 = 标签全 0。共 40 文件。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for shape in MATCH_SHAPES:
        for dur in MATCH_DURS:
            for tm in MATCH_T:
                for k in range(per_group):
                    seed = seed_start + len(paths)
                    x, b_label = _matched_pair(LEN, seed, shape, dur, 1.0)
                    p = out_dir / f"{shape}_L{dur}_T{tm}_s{seed:03d}.npz"
                    np.savez_compressed(p, values=x, b_label=b_label,
                                        a_label=np.zeros(LEN, dtype=int),
                                        t_match=tm, shape=shape, dur=dur, seed=seed)
                    paths.append(p)
    return paths


# ---------------- v4b：吸收场景匹配对（第 3 周验证策略实验） ----------------
# 设计：none 背景 + step 变化（t=1024 起 3σ 阶跃）；A=正常工况切换（Q 保持，全 0）；
# B=持续故障（[1024, 1024+L) 标签 1，之后恢复 P）。A/B 前缀 [0, 1024+L) 逐点相同。
# L ∈ {1024, 2048} 保证滚动记忆（32 窗）在异常段内发生吸收——验证价值的真实战场。
# T_match = 1024+L+1024（匹配区覆盖变化区间 + 吸收窗口）。

V4B_DURS = (1024, 2048)


def generate_suite_v4b(out_dir: Path, per_group: int = 5, seed_start: int = 0) -> list[Path]:
    """v4b 套件：{L 1024, 2048} × 5 seeds = 10 文件（T_match = 1024+L+1024）。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for dur in V4B_DURS:
        for k in range(per_group):
            seed = seed_start + len(paths)
            x, b_label = _matched_pair(LEN, seed, "step", dur, 1.0)
            tm = 1024 + dur + 1024
            p = out_dir / f"step_L{dur}_T{tm}_s{seed:03d}.npz"
            np.savez_compressed(p, values=x, b_label=b_label,
                                a_label=np.zeros(LEN, dtype=int),
                                t_match=tm, shape="step", dur=dur, seed=seed)
            paths.append(p)
    return paths


# ---------------- v4c：交错异常套件（第 3 周验证策略 v2） ----------------
# 动机：R030 v1 发现候选暂存区在长异常段内同质，任何选择策略（含随机）都能拦下异常候选，
# 选择策略无区分度。v4c 用多段异常与正常段交错，保证暂存区（budget 窗）必然混合
# 正常/异常候选——选择策略的判别力在此显现。
# 结构：基线（0-1024 干净）+ 阶跃漂移（t=1024 起 3σ）+ 3 段异常（每段 seg_len 窗，
# 段间正常间隔 gap 窗）+ 尾部正常区。B 语义标签标记异常段。

V4C_SEG_LENS = (8, 16)   # 每段异常窗数
V4C_GAP = 16             # 段间正常间隔（窗）


def generate_suite_v4c(out_dir: Path, per_group: int = 5, seed_start: int = 0) -> list[Path]:
    """v4c 套件：{seg_len 8, 16} × 5 seeds = 10 文件。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for seg_len in V4C_SEG_LENS:
        for k in range(per_group):
            seed = seed_start + len(paths)
            rng = np.random.default_rng(seed)
            t = np.arange(LEN)
            x = np.sin(2 * np.pi * BASE_FREQ * t) + 0.5 * np.sin(2 * np.pi * BASE_FREQ * 3 * t)
            x = x + 0.05 * rng.normal(size=LEN)
            sigma = float(np.std(x[:BASELINE])) + 1e-8
            x[1024:] += 3.0 * sigma  # 阶跃漂移（A 语义的正常切换）
            b_label = np.zeros(LEN, dtype=int)
            pos = 1024 + 8 * 32  # 第一段异常起点（漂移后 8 窗）
            for i in range(3):
                s = pos + i * (seg_len + V4C_GAP) * 32
                e = s + seg_len * 32
                if e >= LEN:
                    break
                x[s:e] += 3.0 * sigma
                b_label[s:e] = 1
            tm = 1024 + 512  # 匹配区覆盖漂移起点与第一段异常之前
            p = out_dir / f"interleave_seg{seg_len}_s{seed:03d}.npz"
            np.savez_compressed(p, values=x, b_label=b_label,
                                a_label=np.zeros(LEN, dtype=int),
                                t_match=tm, shape="step", dur=seg_len * 32,
                                seed=seed)
            paths.append(p)
    return paths


# ---------------- v4：独立验证套件（PROTOCOL §六 冻结协议） ----------------
# 漂移族（与 v1-v3 的 spectral/regime 不同）：trend 线性趋势叠加 / seasonal 季节模式切换 /
#   garch 方差暴涨 / pulse 脉冲工况切换。
# 异常族（与 v2/v3 的阶跃型不同）：short → 间歇型（段跨度内多突发）、
#   l512 → 斜坡型（渐变升-持平-渐变降）。
# 规则：最终配置在 v4 上首次运行、不调参、不利结果照报（R036）。

V4_DRIFTS = ("trend", "seasonal", "garch", "pulse")
V4_DURS = ("short", "l512")


def _trend_drift(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    x = _base_signal(n, seed)
    t = np.arange(n)
    slope = 0.004 * float(np.std(x[:BASELINE]) + 1e-8)
    x[BASELINE:] += slope * (t[BASELINE:] - BASELINE)
    return x, (t >= BASELINE).astype(int)


def _seasonal_drift(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed + 11)
    t = np.arange(n)
    trans = 768
    frac = np.clip((t - BASELINE) / trans, 0, 1)
    lo = np.sin(2 * np.pi * (1 / 128.0) * t)
    hi = np.sin(2 * np.pi * (1 / 5.0) * t)
    mid = np.sin(2 * np.pi * (1 / 32.0) * t)
    x = np.where(t < BASELINE, lo + 0.4 * mid,
                 np.where(t < BASELINE + trans, lo + 0.4 * ((1 - frac) * mid + frac * hi),
                          lo + 0.4 * hi))
    x = x + 0.05 * rng.normal(size=n)
    return x, (t >= BASELINE).astype(int)


def _garch_drift(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed + 12)
    base = _base_signal(n, seed)
    t = np.arange(n)
    # GARCH(1,1) 平稳递归（α+β=0.9<1）生成单位方差噪声；1024 起 σ×2（方差 ×4 暴涨）
    omega, alpha, beta = 0.0005, 0.3, 0.6
    sig2 = np.zeros(n)
    eps = np.zeros(n)
    sig2[0] = omega / (1 - alpha - beta) if (1 - alpha - beta) > 0 else 0.0025
    for i in range(1, n):
        sig2[i] = omega + alpha * eps[i - 1] ** 2 + beta * sig2[i - 1]
        eps[i] = rng.normal() * np.sqrt(sig2[i])
    scale = np.where(t >= BASELINE, 2.0, 1.0)
    return base + eps * scale, (t >= BASELINE).astype(int)


def _pulse_drift(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    base = _base_signal(n, seed)
    t = np.arange(n)
    x = base.copy()
    active = (t >= BASELINE)
    phase = ((t - BASELINE) % 512) < 128  # 周期 512、占空 128 的脉冲工况
    x += active * phase * 2.0
    return x, active.astype(int)


_V4_DRIFT_FN = {"trend": _trend_drift, "seasonal": _seasonal_drift,
                "garch": _garch_drift, "pulse": _pulse_drift}


def _inject_anomalies_v4(x: np.ndarray, seed: int, duration: str) -> np.ndarray:
    rng = np.random.default_rng(seed + 100)
    label = np.zeros(len(x), dtype=int)
    sigma = float(np.std(x[:BASELINE]) + 1e-8)
    pts = rng.integers(1100, 3900, size=4)
    for p in pts:
        x[p] += (6 + 2 * rng.random()) * sigma
        label[p] = 1
    if duration == "short":
        # 间歇型：两处段跨度内各 3 个 8-16 点突发
        for (s_lo, s_hi) in ((1100, 1800), (3000, 3800)):
            s = int(rng.integers(s_lo, s_hi))
            for k in range(3):
                b = s + k * 80
                if b + 16 >= len(x):
                    break
                l = int(rng.integers(8, 16))
                x[b:b + l] += 3.0 * sigma
                label[b:b + l] = 1
    else:
        # l512：斜坡型（128 点渐变升 + 256 点持平 + 128 点渐变降）
        ramp, hold = 128, 256
        up = np.linspace(0.0, 3.0 * sigma, ramp)
        down = np.linspace(3.0 * sigma, 0.0, ramp)
        for (s_lo, s_hi) in ((1100, 1800), (2500, 3200)):
            s = int(rng.integers(s_lo, s_hi))
            e = s + ramp + hold + ramp
            if e >= len(x):
                continue
            x[s:s + ramp] += up
            x[s + ramp:s + ramp + hold] += 3.0 * sigma
            x[s + ramp + hold:e] += down
            label[s:e] = 1
    return label


def generate_series_v4(drift: str, duration: str, seed: int) -> dict:
    assert drift in V4_DRIFTS and duration in V4_DURS
    x, d = _V4_DRIFT_FN[drift](LEN, seed)
    label = _inject_anomalies_v4(x, seed, duration)
    return {"values": x, "anomaly_label": label, "drift_active": d,
            "drift": drift, "duration": duration, "intensity": 1.0, "seed": int(seed)}


def generate_suite_v4(out_dir: Path, per_group: int = 5, seed_start: int = 0) -> list[Path]:
    """v4 套件：4 漂移族 × {short, l512} × per_group 条 = 40 条 → npz。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for dr in V4_DRIFTS:
        for dur in V4_DURS:
            for k in range(per_group):
                seed = seed_start + len(paths)
                d = generate_series_v4(dr, dur, seed)
                p = out_dir / f"{dr}_{dur}_s{seed:03d}.npz"
                np.savez_compressed(p, **{k: v for k, v in d.items() if isinstance(v, np.ndarray)},
                                    drift=dr, duration=dur, intensity=1.0, seed=seed)
                paths.append(p)
    return paths


# ---------------- v5：事件长度/数量解耦套件（P1-01，CODEX_RESEARCH_PLAN） ----------------
# 动机：R021 的"时长主导"结论中，时长 L 与事件内异常点数、段内窗口数共变。
# v5 固定序列长度与总异常点数（512），只变事件长度/数量：
#   A 组（固定总量 512）：L ∈ {16, 64, 256, 512} → 事件数 {32, 8, 2, 1}
#   B 组（固定 L=64）：事件数 {1, 4, 8}（总量 64/256/512，分离数量效应）
# 事件 = 3σ 持续偏移（与 v2 同机制），随机相位与起点，非重叠（最小间隔 32 点），
# 全部位于 t>1024（基线区干净）；不注入点异常（避免混入未受控的短异常——与 v2 的差异点）。

V5_TOTAL = 512
V5_A_LENS = (16, 64, 256, 512)
V5_B_COUNTS = (1, 4, 8)
V5_MIN_GAP = 32


def _place_events(rng: np.random.Generator, n_events: int, L: int,
                  lo: int = 1100, hi: int = 4096) -> list[int]:
    """非重叠随机布点（拒绝采样，最小间隔 V5_MIN_GAP）。返回事件起点列表。"""
    starts: list[int] = []
    tries = 0
    while len(starts) < n_events and tries < 10000:
        tries += 1
        s = int(rng.integers(lo, hi - L))
        if all(abs(s - s0) >= L + V5_MIN_GAP for s0 in starts):
            starts.append(s)
    if len(starts) < n_events:
        raise RuntimeError(f"无法布点 {n_events}×L{L}")
    return sorted(starts)


def generate_series_v5(drift: str, event_len: int, n_events: int, seed: int) -> dict:
    assert drift in DRIFTS_V2
    if drift == "settle":
        x, d = _settle_drift(LEN, seed, 1.0)
    else:
        x, d = _none_drift(LEN, seed)
    rng = np.random.default_rng(seed + 500)
    label = np.zeros(LEN, dtype=int)
    sigma = float(np.std(x[:BASELINE])) + 1e-8
    starts = _place_events(rng, n_events, event_len)
    for s in starts:
        x[s:s + event_len] += 3.0 * sigma + 0.5 * sigma * rng.normal(size=event_len)
        label[s:s + event_len] = 1
    spacings = np.diff(starts).tolist() if len(starts) > 1 else []
    return {"values": x, "anomaly_label": label, "drift_active": d,
            "drift": drift, "event_len": int(event_len), "n_events": int(n_events),
            "event_starts": np.array(starts, dtype=int),
            "event_spacings": np.array(spacings, dtype=int),
            "total_anom": int(n_events * event_len), "seed": int(seed)}


def generate_suite_v5(out_dir: Path, per_group: int = 5, seed_start: int = 0) -> list[Path]:
    """v5 套件：drift {none, settle} × (A 组 4 cells + B 组 3 cells) × per_group 条 = 70 条。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for dr in DRIFTS_V2:
        for L in V5_A_LENS:
            n_ev = V5_TOTAL // L
            for k in range(per_group):
                seed = seed_start + len(paths)
                d = generate_series_v5(dr, L, n_ev, seed)
                p = out_dir / f"{dr}_A_L{L}_n{n_ev}_s{seed:03d}.npz"
                np.savez_compressed(p, **{k: v for k, v in d.items() if isinstance(v, np.ndarray)},
                                    group="A", drift=dr, event_len=L, n_events=n_ev,
                                    total_anom=d["total_anom"], seed=seed)
                paths.append(p)
        for n_ev in V5_B_COUNTS:
            for k in range(per_group):
                seed = seed_start + len(paths)
                d = generate_series_v5(dr, 64, n_ev, seed)
                p = out_dir / f"{dr}_B_L64_n{n_ev}_s{seed:03d}.npz"
                np.savez_compressed(p, **{k: v for k, v in d.items() if isinstance(v, np.ndarray)},
                                    group="B", drift=dr, event_len=64, n_events=n_ev,
                                    total_anom=d["total_anom"], seed=seed)
                paths.append(p)
    return paths


# ---------------- v6：容量条件确认套件（P1-02 第二轮，≥20 seeds） ----------------
# 设计：none 背景 + t=1024 起 3σ 阶跃变化（与 v4b 同机制），B 语义标签 [1024, 1024+L)；
# L ∈ {128, 256, 512, 1024} 覆盖容量条件两侧（C 网格 8–128 下 ρ_m = L/(32C) ∈ [0.03, 4]）。
# 每 cell 20 seeds（CODEX P1-02：关键格点 ≥20 seeds 确认）。

V6_LENS = (128, 256, 512, 1024)


def generate_suite_v6(out_dir: Path, per_group: int = 20, seed_start: int = 0) -> list[Path]:
    """v6 套件：L ∈ {128, 256, 512, 1024} × 20 seeds = 80 文件。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for dur in V6_LENS:
        for k in range(per_group):
            seed = seed_start + len(paths)
            x, b_label = _matched_pair(LEN, seed, "step", dur, 1.0)
            p = out_dir / f"step_L{dur}_s{seed:03d}.npz"
            np.savez_compressed(p, values=x, b_label=b_label,
                                a_label=np.zeros(LEN, dtype=int),
                                t_match=1024 + dur + 1024, shape="step", dur=dur, seed=seed)
            paths.append(p)
    return paths


# ---------------- v7：漂移时间尺度套件（R045，ρ_d = D/(C·s)） ----------------
# 设计：settle 型漂移（频谱迁移 + 均值阶跃），迁移长度 D ∈ {0, 128, 512, 1024}
# （D=0 为突变，单列）；t=1024 起迁移。每 cell 5 seeds。
# 两个子套件：pure（无异常，测漂移后 FPR/恢复时间）与 anom（迁移结束后注入 L=256 段异常）。

V7_TRANS = (0, 128, 512, 1024)


def _settle_variable(n: int, seed: int, trans: int) -> tuple[np.ndarray, np.ndarray]:
    """迁移长度可变的 settle 漂移：频谱在 trans 点内迁移 + 均值阶跃，之后稳定。"""
    rng = np.random.default_rng(seed + 7)
    t = np.arange(n)
    if trans <= 0:
        freq = np.where(t < BASELINE, BASE_FREQ, SHIFT_FREQ).astype(float)
    else:
        t_end = BASELINE + trans
        freq = np.full(n, BASE_FREQ)
        frac = np.clip((t[BASELINE:t_end] - BASELINE) / trans, 0, 1)
        freq[BASELINE:t_end] = BASE_FREQ + (SHIFT_FREQ - BASE_FREQ) * frac
        freq[t_end:] = SHIFT_FREQ
    phase = 2 * np.pi * np.cumsum(freq)
    x = np.sin(phase) + 0.5 * np.sin(3 * phase)
    sigma = float(np.std(x[:BASELINE])) + 1e-8
    x[BASELINE:] += 1.5 * sigma
    x += 0.05 * rng.normal(size=n)
    drift = (t >= BASELINE).astype(int)
    return x, drift


def generate_suite_v7(out_dir: Path, per_group: int = 5, seed_start: int = 0) -> list[Path]:
    """v7 套件：D ∈ {0,128,512,1024} × {pure, anom} × 5 seeds = 40 文件。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for trans in V7_TRANS:
        for variant in ("pure", "anom"):
            for k in range(per_group):
                seed = seed_start + len(paths)
                x, d = _settle_variable(LEN, seed, trans)
                label = np.zeros(LEN, dtype=int)
                if variant == "anom":
                    rng = np.random.default_rng(seed + 100)
                    sigma = float(np.std(x[:BASELINE])) + 1e-8
                    s = int(rng.integers(BASELINE + trans + 256, LEN - 300))
                    x[s:s + 256] += 3.0 * sigma + 0.5 * sigma * rng.normal(size=256)
                    label[s:s + 256] = 1
                p = out_dir / f"D{trans}_{variant}_s{seed:03d}.npz"
                np.savez_compressed(p, values=x, anomaly_label=label, drift_active=d,
                                    trans=trans, variant=variant, seed=seed)
                paths.append(p)
    return paths
