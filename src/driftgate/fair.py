"""公平对照框架（P0-1.5，R026）：统一窗口 KNN 评分器 + 可切换记忆管理。

设计原则（对应评审要求）：固定表示、初始干净前缀、记忆容量、异常评分器、
阈值校准规则——只变记忆管理策略。

策略：
  static      完全不适应：warmup 后记忆冻结
  rolling     无条件滚动更新（无门控、无折扣）
  mmd_gate    朴素 MMD 门控（rbf_mmd 漂移信号 + 固定 warmup 分位数阈值 + Reset-and-Grow）
  lotdc_gate  LOT-DC 门控（切片分位数距离漂移信号 + 同阈值校准 + Reset-and-Grow）

门控策略间唯一差异 = 漂移信号函数；阈值校准/confirm/重置逻辑/折扣参数完全共享。
"""
from __future__ import annotations

import numpy as np

from .drift_monitor import rbf_mmd
from .lot_dc import _sliced_w2


class GateKNN:
    def __init__(self, mode: str, memory_size: int = 32, warmup: int = 16,
                 thr_q: float = 0.95, confirm: int = 4, k: int = 5,
                 alpha: float = 0.0, n_proj: int = 30, warmup_append: bool = True,
                 external_events: np.ndarray | None = None):
        assert mode in ("static", "rolling", "mmd_gate", "lotdc_gate", "ext_gate"), mode
        self.mode = mode
        self.memory_size = memory_size
        self.warmup = warmup
        self.thr_q = thr_q
        self.confirm = confirm
        self.k = k
        self.alpha = alpha
        self.n_proj = n_proj
        self.warmup_append = warmup_append  # False=warmup 只做基线统计不追加记忆（预填记忆保持干净）
        self.external_events = external_events  # ext_gate 模式的窗口级外部事件流（如 ADWIN）
        self.memory: list[np.ndarray] = []
        self._baseline_sig: list[float] = []   # warmup 期漂移信号
        self._thr = None
        self._pending = 0
        self._last_event = -999
        self._refractory = 24
        self._proj = None
        self._q = np.linspace(0.02, 0.98, 50)
        self._t = 0
        self.drift_scores: list[float] = []
        self.anomaly_scores: list[float] = []
        self.drift_events: list[int] = []

    def _drift_signal(self, pooled: np.ndarray) -> float:
        """漂移信号函数（门控策略间的唯一差异点）。"""
        if len(self.memory) < 8:
            return 0.0
        ref = np.array(self.memory[-8:])
        if self.mode == "mmd_gate":
            return rbf_mmd(ref, pooled[None, :])
        # lotdc_gate：切片分位数距离（与 lot_dc.py 同实现）
        if self._proj is None:
            rng = np.random.default_rng(0)
            p = rng.normal(size=(self.n_proj, pooled.shape[0]))
            self._proj = p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-12)
        return _sliced_w2(ref, pooled[None, :], self._proj, self._q)

    def _knn_score(self, pooled: np.ndarray) -> float:
        if len(self.memory) < 1:
            return 0.0
        q = pooled / (np.linalg.norm(pooled) + 1e-12)
        m = np.array(self.memory)
        m = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-12)
        sim = q @ m.T
        kk = min(self.k, len(self.memory))
        return float(np.sort(1.0 - sim)[kk - 1])

    def update(self, pooled: np.ndarray) -> dict:
        t = self._t
        self._t += 1
        step = {}
        step["anomaly_score"] = self._knn_score(pooled)
        if self.mode in ("mmd_gate", "lotdc_gate"):
            step["drift_score"] = self._drift_signal(pooled) if len(self.memory) >= 8 else 0.0
        else:
            step["drift_score"] = 0.0
        # warmup：积累记忆（可关）与基线
        if t < self.warmup:
            if self.warmup_append:
                self.memory.append(pooled)
                if len(self.memory) > self.memory_size:
                    self.memory.pop(0)
            self._baseline_sig.append(step["drift_score"])
            step["drift_event"] = 0
            self.drift_scores.append(step["drift_score"])
            self.anomaly_scores.append(step["anomaly_score"])
            self.drift_events.append(0)
            return step
        # 事件检测（门控策略；统一阈值校准 = warmup 分位数固定阈值 + confirm）
        drift_event = 0
        if self.mode == "ext_gate":
            if (self.external_events is not None and t < len(self.external_events)
                    and self.external_events[t] > 0
                    and (t - self._last_event) > self._refractory):
                drift_event = 1
                self._last_event = t
        elif self.mode in ("mmd_gate", "lotdc_gate"):
            if self._thr is None:
                base = np.array(self._baseline_sig)
                self._thr = float(np.quantile(base[base > 0], self.thr_q)) if (base > 0).any() \
                    else float(np.quantile(base, self.thr_q))
                self._thr = max(self._thr, 1e-12)
            if step["drift_score"] > self._thr:
                self._pending += 1
            else:
                self._pending = 0
            if (self._pending >= self.confirm
                    and (t - self._last_event) > self._refractory):
                drift_event = 1
                self._last_event = t
                self._pending = 0
        # 统一折扣（连续，alpha 共享；默认 0=无折扣）
        if self.alpha > 0 and self._thr:
            d_rel = max(0.0, step["drift_score"] - self._thr) / self._thr
            step["anomaly_score"] = step["anomaly_score"] / (1.0 + self.alpha * d_rel)
        # 记忆管理
        if drift_event:
            self.memory = [pooled]
        elif self.mode == "static":
            pass
        else:  # rolling / mmd_gate / lotdc_gate 无事件时滚动
            self.memory.append(pooled)
            if len(self.memory) > self.memory_size:
                self.memory.pop(0)
        step["drift_event"] = drift_event
        self.drift_scores.append(step["drift_score"])
        self.anomaly_scores.append(step["anomaly_score"])
        self.drift_events.append(drift_event)
        return step

    def run(self, pooled: np.ndarray) -> dict:
        for t in range(len(pooled)):
            self.update(pooled[t])
        return {"drift_scores": np.array(self.drift_scores),
                "anomaly_scores": np.array(self.anomaly_scores),
                "drift_events": np.array(self.drift_events)}


class PatchGateKNN(GateKNN):
    """Patch 级评分器变体（R027）：评分器维度与记忆管理维度正交。

    scorer: "window"（同 GateKNN）/ "patch"（patch 级 KNN）/ "residual"（残差×patchKNN 集成，
    与 LOTDC v12 同式 sqrt(r_norm * k_norm)）。
    记忆管理逻辑（static/rolling/mmd_gate/lotdc_gate）与 GateKNN 完全共享。
    """

    def __init__(self, scorer: str = "window", patch_cap: int = 2048, **kw):
        assert scorer in ("window", "patch", "residual"), scorer
        super().__init__(**kw)
        self.scorer = scorer
        self.patch_cap = patch_cap
        self.patch_memory: np.ndarray | None = None
        self._baseline_knn: list[float] = []  # warmup 期 patch-KNN 原始分数
        self._baseline_res: list[float] = []  # warmup 期输运残差原始分数

    def _raw_scores(self, pooled: np.ndarray, patches: np.ndarray) -> tuple[float, float]:
        """返回 (raw_knn, raw_residual)。window 评分器时二者均为窗口 KNN 距离。"""
        if self.scorer == "window":
            v = super()._knn_score(pooled)
            return v, 0.0
        if self.patch_memory is None or len(self.patch_memory) < self.k:
            return 0.0, 0.0
        mem = self.patch_memory
        p = patches / (np.linalg.norm(patches, axis=1, keepdims=True) + 1e-12)
        m = mem / (np.linalg.norm(mem, axis=1, keepdims=True) + 1e-12)
        sim = p @ m.T
        kk = min(self.k, sim.shape[1])
        per_patch = np.sort(1.0 - sim, axis=1)[:, kk - 1]
        raw_knn = float(np.mean(per_patch))
        if self.scorer == "patch":
            return raw_knn, 0.0
        from .lot_dc import _transport_residual
        raw_res = _transport_residual(patches, mem, reg=0.1)
        return raw_knn, raw_res

    def _combined(self, raw_knn: float, raw_res: float) -> float:
        if self.scorer in ("window", "patch"):
            return raw_knn
        if not self._baseline_knn or not self._baseline_res:
            # warmup 基线未建立：输出未归一化 patch-KNN 值，避免除空基线的巨大值
            return raw_knn
        b0k = float(np.median(self._baseline_knn))
        b0r = float(np.median(self._baseline_res))
        r_norm = raw_res / (b0r + 1e-12)
        k_norm = raw_knn / (b0k + 1e-12)
        return float(np.sqrt(max(r_norm, 0.0) * max(k_norm, 0.0)))

    def update(self, patches: np.ndarray) -> dict:
        pooled = patches.mean(axis=0)
        t = self._t
        self._t += 1
        step = {}
        raw_knn, raw_res = self._raw_scores(pooled, patches)
        step["anomaly_score"] = self._combined(raw_knn, raw_res)
        if self.mode in ("mmd_gate", "lotdc_gate"):
            step["drift_score"] = self._drift_signal(pooled) if len(self.memory) >= 8 else 0.0
        else:
            step["drift_score"] = 0.0
        if t < self.warmup:
            if self.warmup_append:
                self.memory.append(pooled)
                if len(self.memory) > self.memory_size:
                    self.memory.pop(0)
                self._append_patches(patches)
            self._baseline_sig.append(step["drift_score"])
            if self.scorer in ("patch", "residual"):
                self._baseline_knn.append(raw_knn)
                if self.scorer == "residual":
                    self._baseline_res.append(raw_res)
            step["drift_event"] = 0
            self.drift_scores.append(step["drift_score"])
            self.anomaly_scores.append(step["anomaly_score"])
            self.drift_events.append(0)
            return step
        drift_event = 0
        if self.mode in ("mmd_gate", "lotdc_gate"):
            if self._thr is None:
                base = np.array(self._baseline_sig)
                self._thr = float(np.quantile(base[base > 0], self.thr_q)) if (base > 0).any() \
                    else float(np.quantile(base, self.thr_q))
                self._thr = max(self._thr, 1e-12)
            if step["drift_score"] > self._thr:
                self._pending += 1
            else:
                self._pending = 0
            if (self._pending >= self.confirm
                    and (t - self._last_event) > self._refractory):
                drift_event = 1
                self._last_event = t
                self._pending = 0
        if self.alpha > 0 and self._thr:
            d_rel = max(0.0, step["drift_score"] - self._thr) / self._thr
            step["anomaly_score"] = step["anomaly_score"] / (1.0 + self.alpha * d_rel)
        if drift_event:
            self.memory = [pooled]
            self.patch_memory = patches
        elif self.mode == "static":
            pass
        else:
            self.memory.append(pooled)
            if len(self.memory) > self.memory_size:
                self.memory.pop(0)
            self._append_patches(patches)
        step["drift_event"] = drift_event
        self.drift_scores.append(step["drift_score"])
        self.anomaly_scores.append(step["anomaly_score"])
        self.drift_events.append(drift_event)
        return step

    def _append_patches(self, patches: np.ndarray) -> None:
        if self.patch_memory is None:
            self.patch_memory = patches
        else:
            self.patch_memory = np.concatenate([self.patch_memory, patches], axis=0)
        if len(self.patch_memory) > self.patch_cap:
            self.patch_memory = self.patch_memory[-self.patch_cap:]

    def run(self, lat: np.ndarray) -> dict:
        """lat: (n_windows, n_patches, d)。"""
        for t in range(len(lat)):
            self.update(lat[t])
        return {"drift_scores": np.array(self.drift_scores),
                "anomaly_scores": np.array(self.anomaly_scores),
                "drift_events": np.array(self.drift_events)}
