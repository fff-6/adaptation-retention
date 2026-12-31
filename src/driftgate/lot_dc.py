"""LOT-DC v1：潜空间最优传输漂移-异常双通道在线打分。

机制（对应论文核心主张 C1）：
- 漂移通道 drift_score(t)：当前窗口 patch 分布与 regime 记忆库（近期正常窗口池化表示）之间的
  切片 Wasserstein 输运代价——"分布整体移动了多少"。
- 异常通道 anomaly_score(t)：输运残差——把当前窗口的每个 patch 用 Sinkhorn 输运计划
  映射到记忆库空间（barycentric 输运目标），patch 到输运目标之差的均值——
  "即使允许输运也解释不掉的部分"。

记忆管理（漂移门控）：
- 每步计算 MMD 漂移信号；漂移事件（超过基线分位数阈值）触发 Reset-and-Grow：
  清空记忆库并从当前窗口起重建（Credal-TTA 式上下文重置的 AD 化）。
- 无漂移时记忆库滚动更新（保留最近 K 个正常窗口的池化表示）。

全部零梯度：冻结主干 + 纯几何计算（POT Sinkhorn + 切片距离）。
"""
from __future__ import annotations

import numpy as np

try:
    import ot  # POT
    _HAS_POT = True
except ImportError:
    _HAS_POT = False

from .drift_monitor import rbf_mmd


def _sliced_w2(x: np.ndarray, y: np.ndarray, proj: np.ndarray, q: np.ndarray) -> float:
    """切片分位数距离（固定投影方向；支持不等长集合）。

    注意：此为切片分位数距离（30 投影 × 50 分位数网格），非严格 W2——论文口径须一致。
    proj: (n_proj, d) 预生成固定投影矩阵；q: 分位数网格。
    """
    px = np.quantile(x @ proj.T, q, axis=0)   # (n_q, n_proj)
    py = np.quantile(y @ proj.T, q, axis=0)
    return float(np.mean((px - py) ** 2))


def _transport_residual(patches: np.ndarray, memory: np.ndarray, reg: float = 0.05) -> float:
    """patches (p, d) → memory (m, d) 的 Sinkhorn 输运残差（均值 patch 距离）。"""
    a = np.ones(len(patches)) / len(patches)
    b = np.ones(len(memory)) / len(memory)
    M = ot.dist(patches, memory)
    M /= M.max() + 1e-12
    plan = ot.sinkhorn(a, b, M, reg=reg)
    transported = (plan @ memory) / np.clip(plan.sum(axis=1, keepdims=True), 1e-9, None)
    return float(np.mean(np.linalg.norm(patches - transported, axis=1)))


class LOTDC:
    """LOT-DC 双通道在线打分器（窗口级潜表示流输入）。"""

    def __init__(self, memory_size: int = 32, mmd_window: int = 16,
                 drift_quantile: float = 0.95, n_proj: int = 30, reg: float = 0.1,
                 warmup_steps: int = 16, extrapolate: bool = True, alpha: float = 1.0,
                 patch_memory: bool = True, freeze_memory: bool = False, use_residual: bool = True,
                 knn_mode: str = "patch", reset_on_event: bool = True, confirm_steps: int = 3,
                 adaptive_threshold: bool = False, discount_mode: str = "continuous"):
        self.memory_size = memory_size            # 池化窗口数（漂移通道/速度用）
        self.patch_cap = memory_size * 64         # patch 级记忆库上限（memory_size 窗 × 每窗 patch）
        self.mmd_window = mmd_window
        self.drift_quantile = drift_quantile
        self.n_proj = n_proj
        self.reg = reg
        self.warmup_steps = warmup_steps  # 基线期 = 绝对前 warmup_steps 步（须落在漂移前）
        self.extrapolate = extrapolate  # 速度外推输运目标（消融开关）
        self.alpha = alpha  # 漂移条件打分的抑制强度（0=不抑制）
        self.use_patch_memory = patch_memory  # patch 级记忆库开关（False=回退到池化记忆）
        self.memory: list[np.ndarray] = []          # 池化窗口潜表示（异常通道/速度用，事件门控）
        self.history: list[np.ndarray] = []         # 滚动历史（漂移通道参照，永不重置）
        self.patch_memory: np.ndarray | None = None  # patch 级记忆库 (n, d)
        self.freeze_memory = freeze_memory  # 冻结记忆（无事件时不更新；消融/诊断用）
        self.use_residual = use_residual  # 集成中是否含熵残差通道（False=纯 KNN）
        self.knn_mode = knn_mode  # "patch"=patch级 KNN | "window"=窗口级池化 KNN（真实数据最强）
        self.reset_on_event = reset_on_event  # 事件时是否重置锚记忆（False=锚永不更换）
        self.drift_scores: list[float] = []
        self.anomaly_scores: list[float] = []
        self.drift_events: list[int] = []
        self._baseline_mmd: list[float] = []
        self._thr = None
        self._baseline_drift: list[float] = []  # warmup 期漂移分数（作归一化基准）
        self._drift_recent: list[float] = []   # 滚动漂移分数（自适应事件阈值）
        self._baseline_res: list[float] = []   # warmup 期残差通道基线
        self._baseline_knn: list[float] = []   # warmup 期 patch-KNN 基线
        self._last_event_t: int = -999
        self._refractory: int = 24  # 事件不应期（窗口数）
        self._pending: int = 0      # 连续漂移候选计数
        self.confirm_steps: int = confirm_steps  # 漂移确认所需连续候选窗数（持久性先验；S 配置用大值）
        self.adaptive_threshold = adaptive_threshold  # S=滚动自适应阈值 / D=固定 warmup 阈值
        self.discount_mode = discount_mode  # continuous（D）/ gated（事件后不应期）
        self.explain_gamma: float = 2.0  # 可解释性门限：外推后 patch-KNN ≤ γ×基线 → 真漂移
        self.append_gamma: float = 2.0   # 自筛选门限：patch-KNN ≤ γ×基线 → 入记忆
        self._t = 0
        self._proj: np.ndarray | None = None  # 固定投影矩阵（切片分位数距离），首次 update 时按 d 生成
        self._q = np.linspace(0.02, 0.98, 50)

    def _mmd_signal(self, pooled_t: np.ndarray) -> float:
        if len(self.memory) < self.mmd_window:
            return 0.0
        return rbf_mmd(np.array(self.memory[-self.mmd_window:]), pooled_t[None, :])

    def _append_patches(self, patches: np.ndarray) -> None:
        if self.patch_memory is None:
            self.patch_memory = patches
        else:
            self.patch_memory = np.concatenate([self.patch_memory, patches], axis=0)
        if len(self.patch_memory) > self.patch_cap:
            self.patch_memory = self.patch_memory[-self.patch_cap:]

    def update(self, patches: np.ndarray) -> dict:
        """处理第 t 个窗口。patches: (n_patches, d) 该窗口的 patch 级潜表示。

        返回 {'drift_score', 'anomaly_score', 'drift_event'}。
        """
        pooled = patches.mean(axis=0)
        step = {}
        t = self._t
        self._t += 1

        # 漂移通道：切片分位数距离（独立滚动历史 vs 当前窗口 patch 分布）
        # 参照用不重置的 history，避免事件门控记忆库反向干扰通道自身
        if self._proj is None:
            rng = np.random.default_rng(0)
            p = rng.normal(size=(self.n_proj, patches.shape[1]))
            self._proj = p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-12)
        if len(self.history) >= 8:
            recent = np.array(self.history[-8:])
            step["drift_score"] = _sliced_w2(recent, patches, self._proj, self._q)
        else:
            step["drift_score"] = 0.0

        # 异常通道（v12/v13）：双估计器（输运残差 + patch-KNN）对"外推记忆"打分
        raw_residual = 0.0
        raw_knn = 0.0
        if self.patch_memory is not None and len(self.patch_memory) >= 64:
            mem = self.patch_memory
            if len(self.memory) >= 16 and self.extrapolate:
                v = np.mean(np.diff(np.array(self.memory[-8:]), axis=0), axis=0)
                mem = mem + v
            if self.use_residual:
                raw_residual = _transport_residual(patches, mem, self.reg)
            if self.knn_mode == "window":
                mem_pool = np.array(self.memory[-self.memory_size:])
                if len(self.memory) >= 16 and self.extrapolate:
                    v = np.mean(np.diff(np.array(self.memory[-8:]), axis=0), axis=0)
                    mem_pool = mem_pool + v
                q = pooled / (np.linalg.norm(pooled) + 1e-12)
                m = mem_pool / (np.linalg.norm(mem_pool, axis=1, keepdims=True) + 1e-12)
                sim = q @ m.T
                k = min(5, len(mem_pool))
                raw_knn = float(np.sort(1.0 - sim)[k - 1])
            else:
                p = patches / (np.linalg.norm(patches, axis=1, keepdims=True) + 1e-12)
                m = mem / (np.linalg.norm(mem, axis=1, keepdims=True) + 1e-12)
                sim = p @ m.T
                k = min(5, sim.shape[1])
                per_patch = np.sort(1.0 - sim, axis=1)[:, k - 1]
                raw_knn = float(np.mean(per_patch))
        # warmup 基线
        if t < self.warmup_steps:
            self._baseline_drift.append(step["drift_score"])
            if raw_residual > 0:
                self._baseline_res.append(raw_residual)
            if raw_knn > 0:
                self._baseline_knn.append(raw_knn)
        b0 = float(np.median(self._baseline_drift)) if self._baseline_drift else 1e-12
        b0k = float(np.median(self._baseline_knn)) if self._baseline_knn else 1e-12
        d_rel = max(0.0, step["drift_score"] - b0) / (b0 + 1e-12)

        # 漂移事件检测（v16）：滚动自适应阈值 + 持久性确认 + 不应期
        # 阈值 = 最近 64 窗漂移分数的滚动分位数（正常段缓慢变化自动重新基线，
        # 消除长正常段的伪事件风暴）；事件需连续 confirm_steps 窗持续超阈
        # （持久性先验：短于先验的移位视为异常，不触发记忆重置）
        drift_event = 0
        if t < self.warmup_steps:
            self._drift_recent.append(step["drift_score"])
        if t >= self.warmup_steps and len(self._baseline_drift) >= 8:
            if self.adaptive_threshold:
                # S 配置：滚动 64 窗自适应阈值（正常段缓慢变化重新基线）
                self._drift_recent.append(step["drift_score"])
                if len(self._drift_recent) > 64:
                    self._drift_recent.pop(0)
                thr = float(np.quantile(self._drift_recent, self.drift_quantile)) + 1e-12
            else:
                # D 配置：固定 warmup 阈值（对漂移起始敏感）
                thr = float(np.quantile(self._baseline_drift, self.drift_quantile)) + 1e-12
            if step["drift_score"] > thr:
                self._pending += 1
            else:
                self._pending = 0
            if (self._pending >= self.confirm_steps
                    and (t - self._last_event_t) > self._refractory):
                drift_event = 1
                self._last_event_t = t
                self._pending = 0

        # 漂移条件折扣（v15 事件门控版）：仅在漂移事件后的不应期内生效
        # 真实数据（无漂移/罕见事件）几乎不折扣 → 检测保持静态 KNN 水平；
        # 合成漂移（事件周期性触发）→ 折扣覆盖漂移期 → FPR 压制
        if self.discount_mode == "continuous":
            discount = 1.0 + self.alpha * d_rel + self.alpha * d_rel ** 2 / 4.0
        else:
            in_refractory = (t - self._last_event_t) <= self._refractory
            discount = (1.0 + self.alpha * d_rel + self.alpha * d_rel ** 2 / 4.0) if in_refractory else 1.0
        b0r = float(np.median(self._baseline_res)) if self._baseline_res else 1e-12
        r_norm = raw_residual / (b0r + 1e-12)
        k_norm = raw_knn / (b0k + 1e-12)
        if self.knn_mode == "none":
            combined = r_norm  # 纯残差通道（v9 复现）
        elif self.use_residual:
            combined = float(np.sqrt(max(r_norm, 0.0) * max(k_norm, 0.0)))
        else:
            combined = k_norm
        step["raw_residual"] = raw_residual
        step["raw_knn"] = raw_knn
        step["anomaly_score"] = combined / discount

        # 记忆管理（v9）：漂移事件 → Reset-and-Grow；否则滚动更新（freeze 时不动）
        if drift_event and self.reset_on_event:
            self.memory = [pooled]
            self.patch_memory = patches
        elif self.freeze_memory and t >= self.warmup_steps:
            pass  # 冻结锚记忆：仅漂移事件时重置
        else:
            self.memory.append(pooled)
            if len(self.memory) > self.memory_size:
                self.memory.pop(0)
            self._append_patches(patches)
        # 滚动历史（漂移通道参照）：永不重置
        self.history.append(pooled)
        if len(self.history) > 16:
            self.history.pop(0)

        step["drift_event"] = drift_event
        self.drift_scores.append(step["drift_score"])
        self.anomaly_scores.append(step["anomaly_score"])
        self.drift_events.append(drift_event)
        return step

    def run(self, all_patches: np.ndarray) -> dict:
        """批量运行。all_patches: (n_windows, n_patches, d)。"""
        for t in range(len(all_patches)):
            self.update(all_patches[t])
        return {
            "drift_scores": np.array(self.drift_scores),
            "anomaly_scores": np.array(self.anomaly_scores),
            "drift_events": np.array(self.drift_events),
        }
