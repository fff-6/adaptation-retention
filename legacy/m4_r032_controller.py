"""R032 (P2-第4周): 持久性控制的写策略控制器（Policy Controller, PC）。

方法定义与预注册判据 C1-C6 见 refine-logs/R032_PLAN.md（2026-11-25 冻结）。

核心思想（单比特策略控制器）：
  边界地图（R021/R026/R028）显示决策面由两个观测统计量决定：漂移持续性（情节长度）
  与异常时长（已完成情节 EWMA）。控制器以 static_W 起步；当前情节长度超过自适应视界
  H_t 时单向切换到 roll_P（滚动记忆 + patch KNN），记忆重建自情节前 8 个干净窗
  （预漂移锚）。H_t = clip(α × EWMA(已完成情节长度), 8, 64)，H_0=40。

配置空间（clean 4-space，全部 reset_on_event=False / use_residual=False / alpha=0，
评分口径与 LOTDC 一致含速度外推）：static_W / roll_W / roll_P / static_P
参考行（LOTDC 原口径，Table 2 连续性）：S_paper / D_paper

阶段：--v2 --v3 --sens(v2 敏感性) --v4a(匹配对) --tsb(TSB-350 因果口径, checkpoint)
产出：refine-logs/r032_p0_controller_v2v3.csv / r032_p0_sens_v2.csv /
      r032_p0_v4a.csv / r032_p0_controller_tsb.npz；运行日志 r032.log
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJ = Path(__import__('os').environ.get('ADRD_REPO', Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(PROJ / "src"))
sys.path.insert(0, str(PROJ / "third_party" / "TSB-AD"))
from driftgate.lot_dc import LOTDC  # noqa: E402  (仅参考行 S_paper/D_paper)
from driftgate.latents import (  # noqa: E402
    windows_to_pointwise,
    windows_to_pointwise_causal,
)
from TSB_AD.evaluation.metrics import get_metrics  # noqa: E402

WINDOW, STRIDE = 512, 32
N_POINTS = 4096
MEM_CAP = 32
PATCH_CAP = MEM_CAP * 64
K = 5
WARMUP = 8
H0_DEFAULT, ALPHA_DEFAULT, H_MIN, H_MAX, M_RET = 40, 2.0, 8, 64, 4
VUS_SW = 64  # 合成套件 VUS 滑动窗（R021 口径）

S_BASE = dict(memory_size=32, alpha=0.0, freeze_memory=True, reset_on_event=True,
              use_residual=False, knn_mode="window", confirm_steps=16,
              adaptive_threshold=False, discount_mode="continuous")
D_BASE = dict(memory_size=32, alpha=3.0, freeze_memory=False, reset_on_event=True,
              use_residual=True, knn_mode="patch", confirm_steps=1,
              adaptive_threshold=False, discount_mode="continuous")

POLICIES = ("static_W", "roll_W", "roll_P", "static_P")
LOGS = PROJ / "legacy" / "results"


def log(msg: str) -> None:
    print(msg, flush=True)


def _velocity(mem_pool) -> np.ndarray:
    """LOTDC extrapolate 口径：最近 8 窗差分均值外推。"""
    mp = np.asarray(mem_pool)
    if len(mp) >= 16:
        return np.mean(np.diff(mp[-8:], axis=0), axis=0)
    return np.zeros(mp.shape[1])


def _score_window(pooled_t: np.ndarray, mem_pool) -> float:
    mp = np.asarray(mem_pool)
    if len(mp) == 0:
        return 0.0
    m = mp + _velocity(mp)
    q = pooled_t / (np.linalg.norm(pooled_t) + 1e-12)
    m = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-12)
    sim = q @ m.T
    kk = min(K, len(m))
    return float(np.sort(1.0 - sim)[kk - 1])


def _score_patch(patches_t: np.ndarray, pmem, mem_pool) -> float:
    if pmem is None or len(pmem) == 0:
        return 0.0
    m = np.asarray(pmem) + _velocity(mem_pool)
    p = patches_t / (np.linalg.norm(patches_t, axis=1, keepdims=True) + 1e-12)
    m = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-12)
    sim = p @ m.T
    kk = min(K, sim.shape[1])
    return float(np.mean(np.sort(1.0 - sim, axis=1)[:, kk - 1]))


class PurePolicy:
    """clean 4-space 纯配置。统一校准（非重叠参照/留一法）、统一写入纪律（t<WARMUP 不写）。"""

    def __init__(self, mode: str, pooled: np.ndarray, patches: np.ndarray, mem_idx: np.ndarray):
        assert mode in POLICIES, mode
        self.mode = mode
        self.freeze = mode.startswith("static")
        self.patch = mode.endswith("P")
        self.pooled, self.patches = pooled, patches
        self.mem_pool: list[np.ndarray] = list(pooled[mem_idx][-MEM_CAP:])
        self.pmem = (patches[mem_idx].reshape(-1, patches.shape[-1])[-PATCH_CAP:]
                     if self.patch else None)
        self.b0k, self.calib_norm = self._calibrate(mem_idx)
        self.norm: list[float] = []

    def _raw_batch(self, win_idx, ref_idx) -> list[float]:
        """win_idx 各窗对 ref_idx 构建的临时记忆打分（校准用，非重叠）。"""
        mp = list(self.pooled[ref_idx][-MEM_CAP:])
        pp = None
        if self.patch:
            pp = self.patches[ref_idx].reshape(-1, self.patches.shape[-1])[-PATCH_CAP:]
        out = []
        for j in win_idx:
            if self.patch:
                out.append(_score_patch(self.patches[j], pp, mp))
            else:
                out.append(_score_window(self.pooled[j], mp))
        return out

    def _calibrate(self, mem_idx: np.ndarray) -> tuple[float, np.ndarray]:
        n = len(mem_idx)
        if n >= 2 * WARMUP:
            cal, ref = mem_idx[-WARMUP:], mem_idx[:n - WARMUP]
            raws = np.array(self._raw_batch(cal, ref))
        else:
            raws = np.array([self._raw_batch([j], mem_idx[mem_idx != j])[0] for j in mem_idx])
        pos = raws[raws > 0]
        b0k = float(np.median(pos)) if len(pos) else 1e-12
        calib_norm = raws / b0k
        return b0k, calib_norm

    def _raw(self, t: int) -> float:
        if self.patch:
            return _score_patch(self.patches[t], self.pmem, self.mem_pool)
        return _score_window(self.pooled[t], self.mem_pool)

    def step(self, t: int) -> float:
        raw = self._raw(t)
        n = raw / self.b0k
        self.norm.append(n)
        if not self.freeze and t >= WARMUP:
            self.mem_pool.append(self.pooled[t])
            if len(self.mem_pool) > MEM_CAP:
                self.mem_pool.pop(0)
            if self.patch:
                self.pmem = np.concatenate([self.pmem, self.patches[t]], axis=0)[-PATCH_CAP:]
        return n


class PolicyController:
    """单比特策略控制器：static_W → (持续性证据) → roll_P，单向。"""

    def __init__(self, pooled: np.ndarray, patches: np.ndarray, mem_idx: np.ndarray,
                 h0: float = H0_DEFAULT, alpha: float = ALPHA_DEFAULT,
                 completion_switch: bool = False, k_short: int = 3, l_short: float = 20.0):
        self.pooled, self.patches = pooled, patches
        self.h0, self.alpha = h0, alpha
        self.completion_switch = completion_switch
        self.k_short, self.l_short = k_short, l_short
        self.H = float(h0)
        self.pol = PurePolicy("static_W", pooled, patches, mem_idx)
        cn = self.pol.calib_norm[~np.isnan(self.pol.calib_norm)]
        self.thr = float(np.quantile(cn, 0.95)) + 1e-12 if len(cn) else 1e12
        self.run_start: int | None = None
        self.run_len = 0
        self.below = 0
        self.completed: list[int] = []
        self.switched = False
        self.switched_at = -1
        self.switch_cause: str | None = None
        self.latency: int | None = None
        self.norm: list[float] = []

    def _switch(self, t: int, cause: str) -> None:
        self.switched = True
        self.switched_at = t
        self.switch_cause = cause
        self.latency = t - (self.run_start or 0)
        if cause == "persist":
            # 漂移证据：记忆重建自情节前 8 个干净窗（预漂移锚）
            lo = max(WARMUP, (self.run_start or t) - 8)
            idx = np.arange(lo, self.run_start, dtype=int)
        else:
            # 短世界证据：情节刚结束，用最近 8 个干净窗重建
            idx = np.arange(max(WARMUP, t - 8), t, dtype=int)
        self.pol = PurePolicy("roll_P", self.pooled, self.patches, idx)

    def step(self, t: int) -> float:
        a = self.pol.step(t)
        if not self.switched:
            if a > self.thr:
                self.below = 0
                if self.run_start is None:
                    self.run_start = t
                self.run_len += 1
                if self.run_len > self.H:
                    self._switch(t, "persist")
                    a = self.pol.step(t)  # 切换后按新策略重打分并写入
            elif self.run_start is not None:
                self.below += 1
                if self.below >= M_RET:
                    self.completed.append(self.run_len)
                    self.H = float(np.clip(self.alpha * np.mean(self.completed),
                                           H_MIN, H_MAX))
                    if (self.completion_switch and not self.switched
                            and len(self.completed) >= self.k_short
                            and float(np.mean(self.completed)) <= self.l_short):
                        self._switch(t, "short")
                        a = self.pol.step(t)
                    self.run_start = None
                    self.run_len = 0
                    self.below = 0
        self.norm.append(a)
        return a


def rolling_fpr(sc_pts: np.ndarray) -> float:
    """R021 无事件抑制分支口径：过去 512 点滚动 95 分位阈值，统计 1024 点后的 FPR。"""
    thr = pd.Series(sc_pts).rolling(512, min_periods=512).quantile(0.95).to_numpy()
    flags = sc_pts > (thr + 1e-12)
    return float(np.mean(flags[1024:]))


def run_lotdc_ref(lat: np.ndarray, pooled: np.ndarray, mem_idx: np.ndarray, cfg: str) -> np.ndarray:
    """参考行 S_paper/D_paper：LOTDC 原口径（与 m4_p0_2x2 一致）。"""
    det = LOTDC(**(S_BASE if cfg == "S_paper" else D_BASE))
    det.memory = list(pooled[mem_idx][-det.memory_size:])
    det.patch_memory = lat[mem_idx].reshape(-1, lat.shape[-1])[-det.patch_cap:]
    return det.run(lat)["anomaly_scores"]


def eval_synthetic_series(suite: Path, cache: Path, fname: Path,
                          h0: float = H0_DEFAULT, alpha: float = ALPHA_DEFAULT,
                          with_refs: bool = True) -> dict:
    s = np.load(suite / fname.name)
    d = np.load(cache / fname.name)
    lat, starts = d["lat"], d["starts"]
    pooled = lat.mean(axis=1)
    label = s["anomaly_label"]
    mem_idx = np.where(starts + WINDOW <= 1024)[0]
    row = {"file": fname.stem, "drift": str(s["drift"]), "duration": str(s["duration"])}
    if "position" in s.files:
        row["position"] = str(s["position"])

    def series_metric(sc_win: np.ndarray) -> float:
        sp = windows_to_pointwise(sc_win, starts, N_POINTS, STRIDE, WINDOW)
        if label.any():
            return float(get_metrics(sp, label, slidingWindow=VUS_SW)["VUS-PR"])
        return rolling_fpr(sp)

    for pol_name in POLICIES:
        pol = PurePolicy(pol_name, pooled, lat, mem_idx)
        sc = np.array([pol.step(t) for t in range(len(pooled))])
        row[f"{pol_name}_{'vus' if label.any() else 'fpr'}"] = series_metric(sc)
    pc = PolicyController(pooled, lat, mem_idx, h0=h0, alpha=alpha)
    sc = np.array([pc.step(t) for t in range(len(pooled))])
    row[f"PC_{'vus' if label.any() else 'fpr'}"] = series_metric(sc)
    row["PC_switched"] = int(pc.switched)
    row["PC_switch_t"] = pc.switched_at
    row["PC_latency"] = pc.latency if pc.latency is not None else -1
    if with_refs:
        for ref in ("S_paper", "D_paper"):
            sc_ref = run_lotdc_ref(lat, pooled, mem_idx, ref)
            row[f"{ref}_{'vus' if label.any() else 'fpr'}"] = series_metric(sc_ref)
    return row


def cell_key(row: pd.Series, v3: bool) -> tuple:
    return (row["drift"], row["duration"]) if not v3 else (row["drift"], row["duration"],
                                                            row["position"])


def summarize(df: pd.DataFrame, v3: bool, tag: str) -> None:
    vus_cols = [c for c in df.columns if c.endswith("_vus")]
    df_v = df.dropna(subset=["static_W_vus"])
    cells = {}
    for _, r in df_v.iterrows():
        cells.setdefault(cell_key(r, v3), []).append(r)
    log(f"\n=== [{tag}] cell 汇总（每 cell {len(next(iter(cells.values())))} seeds 均值）===")
    header = f"{'cell':38s} " + " ".join(f"{c:>10s}" for c in ("static_W", "roll_W", "roll_P",
                                                               "static_P", "PC"))
    log(header)
    rec_list, pc_mins, fix_mins = [], [], {c: [] for c in POLICIES}
    for key, rows in sorted(cells.items()):
        sub = pd.DataFrame(rows)
        means = {c: sub[c].mean() for c in ("static_W_vus", "roll_W_vus", "roll_P_vus",
                                            "static_P_vus", "PC_vus")}
        oracle = max(means[c] for c in ("static_W_vus", "roll_W_vus", "roll_P_vus",
                                        "static_P_vus"))
        rec = means["PC_vus"] / max(oracle, 1e-6)
        rec_list.append(rec)
        pc_mins.append(means["PC_vus"])
        for c in POLICIES:
            fix_mins[c].append(means[f"{c}_vus"])
        log(f"{str(key):38s} " + " ".join(f"{v:10.3f}" for v in
                                          (means['static_W_vus'], means['roll_W_vus'],
                                           means['roll_P_vus'], means['static_P_vus'],
                                           means['PC_vus'])))
    # C1：PC ≥85% oracle 的 cell 占比
    c1_frac = float(np.mean([r >= 0.85 for r in rec_list]))
    log(f"[{tag}] C1: ≥85% 回收率 cell 占比 = {c1_frac:.2%} ({'PASS' if c1_frac >= 0.8 else 'FAIL'})")
    # C2：maximin 对照
    best_fix = max(min(fix_mins[c]) for c in POLICIES)
    c2 = min(pc_mins) >= best_fix
    log(f"[{tag}] C2: min_cell(PC)={min(pc_mins):.3f} vs 最强固定配置的 min_cell={best_fix:.3f}"
        f" ({'PASS' if c2 else 'FAIL'})")
    # C4：切换诊断（drift cell 应≈1，no-drift 应≈0）
    df_v2 = df_v.copy()
    df_v2["switched"] = df_v2["PC_switched"].astype(float)
    for dr in ("none", "settle"):
        sub = df_v2[df_v2.drift == dr]
        if len(sub):
            sw_rate = sub.groupby("file").PC_switched.max().mean()
            lat = sub[sub.PC_latency > 0].PC_latency.median() if (sub.PC_latency > 0).any() else float("nan")
            log(f"[{tag}] C4: drift={dr:6s} 切换率={sw_rate:.2f} 中位延迟={lat} 窗")


def phase_v2() -> int:
    return _phase_synthetic("v2", v3=False)


def phase_v3() -> int:
    return _phase_synthetic("v3", v3=True)


def _phase_synthetic(suite_name: str, v3: bool) -> int:
    suite = PROJ / "data" / "synthetic" / suite_name
    cache = PROJ / "data" / "synthetic" / f"{suite_name}_latents"
    files = sorted(cache.glob("*.npz"))
    out_csv = LOGS / f"r032_p0_controller_{suite_name}.csv"
    rows, done = [], set()
    if out_csv.exists():
        old = pd.read_csv(out_csv)
        rows = old.to_dict("records")
        done = set(old["file"])
    t0 = time.time()
    for f in files:
        if f.stem in done:
            continue
        rows.append(eval_synthetic_series(suite, cache, f))
        if len(rows) % 10 == 0:
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            log(f"[R032/{suite_name}] {len(rows)}/{len(files)} ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    log(f"[R032/{suite_name}] saved {out_csv.name} ({len(df)} rows, {time.time()-t0:.0f}s)")
    summarize(df, v3, suite_name)
    return 0


def phase_sens() -> int:
    suite = PROJ / "data" / "synthetic" / "v2"
    cache = PROJ / "data" / "synthetic" / "v2_latents"
    files = sorted(cache.glob("*.npz"))
    grid = [(h, a) for h in (24, 40, 56) for a in (1.5, 2.0)]
    rows, t0 = [], time.time()
    for f in files:
        for h0, alpha in grid:
            r = eval_synthetic_series(suite, cache, f, h0=h0, alpha=alpha, with_refs=False)
            r = {k: v for k, v in r.items() if k in
                 ("file", "drift", "duration", "PC_vus", "PC_fpr", "PC_switched", "PC_latency")}
            r["h0"], r["alpha"] = h0, alpha
            rows.append(r)
        if len(rows) % 60 == 0:
            log(f"[R032/sens] {len(rows)//6}/{len(files)} ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    df.to_csv(LOGS / "r032_p0_sens_v2.csv", index=False)
    log("\n[R032/sens] 主判据 C1 随 (H0, α) 的敏感性（v2 VUS cell 回收率占比）:")
    base = pd.read_csv(LOGS / "r032_p0_controller_v2.csv")
    oracles = {}
    for _, r in base.iterrows():
        if pd.isna(r.get("static_W_vus")):
            continue
        key = (r["drift"], r["duration"])
        oracles.setdefault(key, []).append(
            max(r["static_W_vus"], r["roll_W_vus"], r["roll_P_vus"], r["static_P_vus"]))
    for h0, alpha in grid:
        sub = df[(df.h0 == h0) & (df.alpha == alpha)]
        fracs = []
        for (dr, du), orc in oracles.items():
            cell = sub[(sub.drift == dr) & (sub.duration == du)]
            if not len(cell):
                continue
            fracs.extend([v / max(np.mean(orc), 1e-6) for v in cell.PC_vus])
        log(f"  H0={h0:2d} α={alpha:.1f}: ≥85% 回收率占比={np.mean([f >= 0.85 for f in fracs]):.2%}"
            f" (回收率均值 {np.mean(fracs):.3f})")
    return 0


def phase_v4a() -> int:
    suite = PROJ / "data" / "synthetic" / "v4a"
    cache = PROJ / "data" / "synthetic" / "v4a_latents"
    files = sorted(cache.glob("*.npz"))
    rows, t0 = [], time.time()
    for f in files:
        s = np.load(suite / f.name)
        d = np.load(cache / f.name)
        lat, starts = d["lat"], d["starts"]
        pooled = lat.mean(axis=1)
        b_label = s["b_label"]
        mem_idx = np.where(starts + WINDOW <= 768)[0]  # v4a 干净前缀 768（附录口径）
        pc = PolicyController(pooled, lat, mem_idx)
        sc = np.array([pc.step(t) for t in range(len(pooled))])
        sp = windows_to_pointwise(sc, starts, N_POINTS, STRIDE, WINDOW)
        vus_b = float(get_metrics(sp, b_label, slidingWindow=VUS_SW)["VUS-PR"])
        # R = 故障段召回（校准区 95 分位逐点阈值）；F1 理论上限 = 2R(1-R)（论文 §4.5）
        cal_pts = sp[:768]
        thr_p = float(np.quantile(cal_pts, 0.95)) + 1e-12
        seg = b_label > 0
        flags = sp > thr_p
        r_recall = float(np.mean(flags[seg])) if seg.any() else float("nan")
        rows.append({"file": f.stem, "dur": str(s["dur"]), "PC_vus_B": vus_b,
                     "R": r_recall, "F1_cap": 2 * r_recall * (1 - r_recall),
                     "PC_switched": int(pc.switched)})
        log(f"[R032/v4a] {len(rows)}/{len(files)} ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    df.to_csv(LOGS / "r032_p0_v4a.csv", index=False)
    log(f"\n[R032/v4a] C5: PC 决策确定性（A/B 同分数→同决策，逐点相同）；"
        f"B 流 VUS={df.PC_vus_B.mean():.3f}, R={df.R.mean():.3f}, "
        f"F1 上限 2R(1-R)={df.F1_cap.mean():.3f}")
    return 0


def phase_tsb(shard: int | None = None, n_shards: int = 1) -> int:
    from driftgate.tsb import load_univariate, compute_metrics  # noqa: E402
    from TSB_AD.utils.slidingWindows import find_length_rank  # noqa: E402
    cache = PROJ / "data" / "tsbadu_latents"
    global_ckpt = LOGS / "r032_p0_controller_tsb.npz"
    done_g, _, _ = _load_tsb_ckpt(global_ckpt)
    done_g = set(done_g)
    out = LOGS / (f"r032_p0_controller_tsb_s{shard}.npz" if shard is not None else global_ckpt)
    files = sorted(cache.glob("*.npz"))
    if shard is not None:
        files = [f for i, f in enumerate(files) if i % n_shards == shard]
    done, pc_list, sw_list = _load_tsb_ckpt(out)
    done_set = set(done) | done_g
    t0 = time.time()
    for i, c in enumerate(files):
        stem = c.stem + ".csv"
        if stem in done_set:
            continue
        values, labels = load_univariate(stem)
        d = np.load(c)
        lat, starts = d["lat"], d["starts"]
        pooled = lat.mean(axis=1)
        first_anom = int(np.argmax(labels > 0)) if labels.any() else len(values)
        clean = (starts + WINDOW) <= min(first_anom, len(values))
        mem_idx = np.where(clean)[0]
        if len(mem_idx) == 0:
            mem_idx = np.arange(min(8, len(starts)))
        sw = int(find_length_rank(values.reshape(-1, 1), rank=1))
        pc = PolicyController(pooled, lat, mem_idx)
        sc_pc = np.array([pc.step(t) for t in range(len(pooled))])
        pol = PurePolicy("static_W", pooled, lat, mem_idx)
        sc_sw = np.array([pol.step(t) for t in range(len(pooled))])
        pc_list.append(compute_metrics(
            windows_to_pointwise_causal(sc_pc, starts, len(values), STRIDE, WINDOW),
            labels, sliding_window=sw)["VUS-PR"])
        sw_list.append(compute_metrics(
            windows_to_pointwise_causal(sc_sw, starts, len(values), STRIDE, WINDOW),
            labels, sliding_window=sw)["VUS-PR"])
        done.append(stem)
        if (i + 1) % 10 == 0:
            np.savez(out, files=np.array(done), pc_vus=np.array(pc_list),
                     sw_vus=np.array(sw_list))
            log(f"[R032/tsb{'/s%d' % shard if shard is not None else ''}] "
                f"{len(done)}/{len(files)} ({time.time()-t0:.0f}s)")
    np.savez(out, files=np.array(done), pc_vus=np.array(pc_list), sw_vus=np.array(sw_list))
    pc, sw = np.array(pc_list), np.array(sw_list)
    log(f"[R032/tsb{'/s%d' % shard if shard is not None else ''}] 分片内: "
        f"PC={pc.mean():.4f} vs static_W={sw.mean():.4f} (n={len(pc)})")
    return 0


def _load_tsb_ckpt(path: Path) -> tuple[list, list, list]:
    if not Path(path).exists():
        return [], [], []
    old = np.load(path, allow_pickle=True)
    return list(old["files"]), list(old["pc_vus"]), list(old["sw_vus"])


def phase_tsb_merge() -> int:
    rows = {}
    for sh in (None, 0, 1, 2, 3):
        p = LOGS / (f"r032_p0_controller_tsb_s{sh}.npz" if sh is not None
                    else "r032_p0_controller_tsb.npz")
        done, pc, sw = _load_tsb_ckpt(p)
        for f, pv, sv in zip(done, pc, sw):
            if f not in rows:
                rows[f] = (pv, sv)
    files = sorted(rows)
    pc = np.array([rows[f][0] for f in files])
    sw = np.array([rows[f][1] for f in files])
    np.savez(LOGS / "r032_p0_controller_tsb_merged.npz", files=np.array(files),
             pc_vus=pc, sw_vus=sw)
    log(f"\n[R032/tsb/merge] TSB-350 因果口径 (n={len(files)}): "
        f"PC={pc.mean():.4f} (median {np.median(pc):.4f}) "
        f"vs static_W={sw.mean():.4f} (median {np.median(sw):.4f})")
    try:
        from scipy import stats as sps
        w, p = sps.wilcoxon(pc, sw)
        c3 = pc.mean() >= 0.195 and p > 0.05
        log(f"[R032/tsb/merge] C3: PC mean≥0.195 {'PASS' if pc.mean() >= 0.195 else 'FAIL'} | "
            f"Wilcoxon p={p:.4f} ({'PASS' if p > 0.05 else 'FAIL'}) | 合计 {'PASS' if c3 else 'FAIL'}")
    except ImportError:
        log("[R032/tsb/merge] scipy 缺失，跳过 Wilcoxon")
    return 0


GRID_H = (24, 40, 56)
GRID_A = (1.5, 2.0)


def _phase_b(suite_name: str, v3: bool, h0: float | None, alpha: float | None) -> int:
    """R032b（修订）：完成触发短世界切换（completion_switch=True, k_short=3, l_short=20）。
    v2：全网格选择；v3：选定配置 held-out 验证。见 R032b_PLAN.md。"""
    suite = PROJ / "data" / "synthetic" / suite_name
    cache = PROJ / "data" / "synthetic" / f"{suite_name}_latents"
    files = sorted(cache.glob("*.npz"))
    grid = [(h, a) for h in GRID_H for a in GRID_A] if h0 is None else [(h0, alpha)]
    out_csv = LOGS / f"r032b_grid_{suite_name}.csv"
    rows = []
    t0 = time.time()
    for f in files:
        s = np.load(suite / f.name)
        d = np.load(cache / f.name)
        lat, starts = d["lat"], d["starts"]
        pooled = lat.mean(axis=1)
        label = s["anomaly_label"]
        mem_idx = np.where(starts + WINDOW <= 1024)[0]
        for h, a in grid:
            pc = PolicyController(pooled, lat, mem_idx, h0=h, alpha=a, completion_switch=True)
            sc = np.array([pc.step(t) for t in range(len(pooled))])
            sp = windows_to_pointwise(sc, starts, N_POINTS, STRIDE, WINDOW)
            row = {"file": f.stem, "drift": str(s["drift"]), "duration": str(s["duration"]),
                   "h0": h, "alpha": a,
                   "PC_vus": (float(get_metrics(sp, label, slidingWindow=VUS_SW)["VUS-PR"])
                              if label.any() else rolling_fpr(sp)),
                   "PC_switched": int(pc.switched),
                   "switch_cause": pc.switch_cause or "",
                   "PC_latency": pc.latency if pc.latency is not None else -1}
            if "position" in s.files:
                row["position"] = str(s["position"])
            rows.append(row)
        if len(rows) % 30 == 0:
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            log(f"[R032b/{suite_name}] {len(rows)//len(grid)}/{len(files)} ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    # 对照主配置 CSV 的 clean-4 oracle，计算 C1 回收率
    base = pd.read_csv(LOGS / f"r032_p0_controller_{suite_name}.csv")
    cells = {}
    for _, r in base.iterrows():
        if pd.isna(r.get("static_W_vus")):
            continue
        cells.setdefault(cell_key(r, v3), []).append(
            max(r["static_W_vus"], r["roll_W_vus"], r["roll_P_vus"], r["static_P_vus"]))
    log(f"\n[R032b/{suite_name}] C1 回收率（completion_switch=True, k=3, l=20）:")
    best = None
    for (h, a) in grid:
        sub = df[(df.h0 == h) & (df.alpha == a)].dropna(subset=["PC_vus"])
        rec = []
        for key, orc in cells.items():
            m = sub
            for field, val in zip(("drift", "duration", "position"), key):
                m = m[m[field] == val]
            if len(m):
                rec.extend([v / max(np.mean(orc), 1e-6) for v in m.PC_vus])
        c1 = float(np.mean([r >= 0.85 for r in rec])) if rec else 0.0
        if best is None or c1 > best[0]:
            best = (c1, h, a)
        log(f"  H0={h:2d} α={a:.1f}: C1 占比={c1:.2%} 回收率均值={np.mean(rec):.3f}")
    log(f"[R032b/{suite_name}] 网格最优: H0={best[1]} α={best[2]} (C1={best[0]:.2%})")
    return 0


def phase_v2b() -> int:
    return _phase_b("v2", v3=False, h0=None, alpha=None)


def phase_v3b(h0: float, alpha: float) -> int:
    return _phase_b("v3", v3=True, h0=h0, alpha=alpha)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2", action="store_true")
    ap.add_argument("--v3", action="store_true")
    ap.add_argument("--sens", action="store_true")
    ap.add_argument("--v4a", action="store_true")
    ap.add_argument("--tsb", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--v2b", action="store_true")
    ap.add_argument("--v3b", action="store_true")
    ap.add_argument("--h0", type=float, default=None)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--tsb-shard", type=int, default=None)
    ap.add_argument("--tsb-shards", type=int, default=1)
    ap.add_argument("--tsb-merge", action="store_true")
    args = ap.parse_args()
    if args.all:
        for fn in (phase_v2, phase_v3, phase_sens, phase_v4a, phase_tsb):
            rc = fn()
            if rc:
                sys.exit(rc)
        sys.exit(0)
    if args.v2b:
        sys.exit(phase_v2b())
    if args.v3b:
        if args.h0 is None or args.alpha is None:
            log("--v3b 需要 --h0 与 --alpha（网格在 v2 上选定）")
            sys.exit(2)
        sys.exit(phase_v3b(args.h0, args.alpha))
    if args.tsb_merge:
        sys.exit(phase_tsb_merge())
    if args.tsb_shard is not None:
        sys.exit(phase_tsb(args.tsb_shard, args.tsb_shards))
    if args.v2:
        sys.exit(phase_v2())
    if args.v3:
        sys.exit(phase_v3())
    if args.sens:
        sys.exit(phase_sens())
    if args.v4a:
        sys.exit(phase_v4a())
    if args.tsb:
        sys.exit(phase_tsb())
    ap.print_help()
