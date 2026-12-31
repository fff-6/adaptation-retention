"""S4 Correction — Targeted Re-evaluation（定向重算，不重跑全量）。

对 350 条序列逐单元比较原实现与修正实现：
- causal 映射：windows_to_pointwise_causal（原，空隙线性插值） vs windows_to_pointwise_causal_hold（修正，hold）
- raw 配置：固定 stride-32 窗口分数错位映射（原） vs 用 latent starts 提取 raw 窗口并重算 KNN/rolling/memstream（修正）
- symmetric 映射规则不变；对不受影响的单元复用 R042 CSV（逐位验证修正分数与原分数一致）。

只对发生变化的单元计算 VUS-PR；同时为发生变化的 causal 单元提取逐事件延迟（供事件统计合并）。

输出：refine-logs/section4_corrected/corrected_results.jsonl（断点续跑；先写 full，后写 crop）
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "legacy"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "TSB-AD"))
import m4_p0_audit2 as A  # noqa: E402
from driftgate.latents import windows_to_pointwise_causal_hold  # noqa: E402

OUT_DIR = ROOT / "legacy" / "results" / "section4_corrected"
REF_CSV = ROOT / "legacy" / "results" / "r042_p0_audit2_per_series.csv"
LEN_CSV = ROOT / "legacy" / "results" / "section4_supplementary" / "EFFECTIVE_STRIDE_PER_SERIES.csv"

CAUSAL_CFGS = ("static_knn", "static_knn_oracle", "frozen_anchor", "frozen_anchor_oracle",
               "rolling_knn", "memstream_beta", "raw_static_knn", "raw_static_knn_oracle",
               "raw_rolling_knn")
SYM_CFGS = ("static_knn", "static_knn_oracle", "frozen_anchor", "frozen_anchor_oracle",
            "rolling_knn", "memstream_beta", "raw_static_knn", "raw_static_knn_oracle",
            "raw_rolling_knn")
POINT_CFGS = ("sliding_variance", "rolling_zscore")
CELLS = ([(c, "causal") for c in CAUSAL_CFGS] + [(c, "symmetric") for c in SYM_CFGS])


def event_delays(pts, labels, calib_end=1024):
    """返回 (逐事件对齐列表（漏检=-1）, 漏检数, 阈值)。事件顺序与标签连续段一致。"""
    thr = float(np.quantile(pts[:calib_end], 0.95))
    alarms = pts > thr
    idx = np.where(labels > 0)[0]
    if not len(idx):
        return [], 0, thr
    bounds = np.where(np.diff(idx) > 1)[0]
    ev_starts = np.concatenate([[0], bounds + 1])
    ev_ends = np.concatenate([bounds, [len(idx) - 1]])
    aligned, missed = [], 0
    for a, b in zip(ev_starts, ev_ends):
        seg = np.arange(idx[a], idx[b] + 1)
        hit = np.where(alarms[seg])[0]
        if len(hit):
            aligned.append(int(hit[0]))
        else:
            aligned.append(-1)
            missed += 1
    return aligned, missed, thr


def raw_corrected(values, starts, W=512):
    """按 latent starts 提取 raw 窗口（逐窗 z-norm），与 latent 完全同起点。"""
    rw = np.stack([values[s:s + W] for s in starts]).astype(float)
    rw = (rw - rw.mean(axis=1, keepdims=True)) / (rw.std(axis=1, keepdims=True) + 1e-8)
    return rw


def series_work(args):
    stem, sw_ref, want_crop = args
    crop_only = want_crop == "crop"
    c = next(A.TSB_CACHE.glob(f"{stem}.npz"))
    values, labels = A.load_univariate(stem + ".csv")
    d = np.load(c)
    lat, starts = d["lat"], d["starts"]
    pooled = lat.mean(axis=1)
    n = len(values)
    first_anom = int(np.argmax(labels > 0)) if labels.any() else n
    clean = (starts + A.WINDOW) <= min(first_anom, n)
    normal_all = np.array([i for i in range(len(starts))
                           if (starts[i] + A.WINDOW) <= n
                           and not (labels[starts[i]:starts[i] + A.WINDOW] > 0).any()], dtype=int)
    mem_c = pooled[np.where(clean)[0]][-A.MEM_CAP:] if clean.any() else pooled[:A.MEM_CAP]
    mem_o = pooled[normal_all][-A.MEM_CAP:] if len(normal_all) else pooled[:A.MEM_CAP]

    sc = {}
    sc["static_knn"] = A.latent_knn_score(pooled, mem_c, k=A.K)
    sc["static_knn_oracle"] = A.latent_knn_score(pooled, mem_o, k=A.K)
    for tag, mi in (("frozen_anchor", np.where(clean)[0]), ("frozen_anchor_oracle", normal_all)):
        det = A.LOTDC(**A.S_BASE)
        if len(mi):
            det.memory = list(pooled[mi][-det.memory_size:])
            det.patch_memory = lat[mi].reshape(-1, lat.shape[-1])[-det.patch_cap:]
        sc[tag] = det.run(lat)["anomaly_scores"]
    sc["rolling_knn"] = A.online_scores(pooled, mem_c, "rolling")
    pre = (np.array([A.knn(pooled[t], list(mem_c)) for t in np.where(clean)[0]])
           if clean.any() else np.array([1.0]))
    beta = float(np.median(pre)) * 2.0
    sc["memstream_beta"] = A.online_scores(pooled, mem_c, "beta", beta)

    # raw 原实现（固定 stride 32 窗口 + latent starts 错位映射）与修正实现（latent starts 窗口）
    rw_o, rw_starts_o = A.raw_windows_znorm(values)
    rw_clean_o = (rw_starts_o + A.WINDOW) <= min(first_anom, n)
    rw_mem_o = rw_o[np.where(rw_clean_o)[0]][-A.MEM_CAP:] if rw_clean_o.any() else rw_o[:A.MEM_CAP]
    rw_normal_o = np.array([i for i in range(len(rw_starts_o))
                            if (rw_starts_o[i] + A.WINDOW) <= n
                            and not (labels[rw_starts_o[i]:rw_starts_o[i] + A.WINDOW] > 0).any()],
                           dtype=int)
    rw_mem_o_oracle = rw_o[rw_normal_o][-A.MEM_CAP:] if len(rw_normal_o) else rw_o[:A.MEM_CAP]
    raw_o = {
        "raw_static_knn": A.latent_knn_score(rw_o, rw_mem_o, k=A.K),
        "raw_static_knn_oracle": A.latent_knn_score(rw_o, rw_mem_o_oracle, k=A.K),
        "raw_rolling_knn": A.online_scores(rw_o, rw_mem_o, "rolling"),
    }
    rw_c = raw_corrected(values, starts)
    rw_mem_c = rw_c[np.where(clean)[0]][-A.MEM_CAP:] if clean.any() else rw_c[:A.MEM_CAP]
    rw_mem_c_o = rw_c[normal_all][-A.MEM_CAP:] if len(normal_all) else rw_c[:A.MEM_CAP]
    raw_c = {
        "raw_static_knn": A.latent_knn_score(rw_c, rw_mem_c, k=A.K),
        "raw_static_knn_oracle": A.latent_knn_score(rw_c, rw_mem_c_o, k=A.K),
        "raw_rolling_knn": A.online_scores(rw_c, rw_mem_c, "rolling"),
    }

    # 逐点：原 causal vs 修正 causal；symmetric（规则不变，但 raw 分数改变）
    pts_orig = {}
    pts_fix = {}
    for name in SYM_CFGS:
        if name.startswith("raw_"):
            so_, sc_ = raw_o[name], raw_c[name]
        else:
            so_ = sc_ = sc[name]
        # 修正路径断言：分数序列必须与映射 starts 等长（禁止 zip 静默截断）
        assert len(sc_) == len(starts), f"{stem} {name} corrected len mismatch"
        # 原路径：raw 分数可长于 latent starts，由 zip 截断复刻历史行为
        pts_orig[(name, "causal")] = A.windows_to_pointwise_causal(so_, starts, n, A.STRIDE, A.WINDOW)
        pts_fix[(name, "causal")] = windows_to_pointwise_causal_hold(sc_, starts, n, A.STRIDE, A.WINDOW)
        pts_orig[(name, "symmetric")] = A.windows_to_pointwise(so_, starts, n, A.STRIDE, A.WINDOW)
        pts_fix[(name, "symmetric")] = A.windows_to_pointwise(sc_, starts, n, A.STRIDE, A.WINDOW)

    row = {"file": stem, "n_points": n, "n_windows": len(starts)}
    for name, mapping in CELLS:
        key = f"{name}__{mapping}"
        changed = bool(not np.array_equal(pts_fix[(name, mapping)], pts_orig[(name, mapping)]))
        row[f"{key}__changed"] = changed
        if not changed:
            row[key] = None  # 复用 R042 CSV
            continue
        if not crop_only:
            vus = float(A.generate_curve(labels.astype(int),
                                         np.asarray(pts_fix[(name, mapping)], dtype=float).ravel(),
                                         sw_ref, "opt", 250)[-1])
            row[key] = vus
            if mapping == "causal":
                aligned, missed, _ = event_delays(pts_fix[(name, mapping)], labels)
                det = [d for d in aligned if d >= 0]
                row[f"{key}__delay"] = float(np.mean(det)) if det else float("nan")
                row[f"{key}__missed"] = missed
                row[f"{key}__per_event"] = aligned  # 与事件顺序对齐，漏检 = -1
    if want_crop:
        crop = int(starts[0] + A.WINDOW)
        lab_c = labels[crop:]
        for name, mapping in CELLS:
            key = f"{name}__{mapping}"
            if row.get(f"{key}__changed") and lab_c.any():
                vus = float(A.generate_curve(lab_c.astype(int),
                                             np.asarray(pts_fix[(name, mapping)][crop:], dtype=float).ravel(),
                                             sw_ref, "opt", 250)[-1])
                row[f"{key}__crop"] = vus
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--with-crop", action="store_true", help="全量+裁剪一次算")
    ap.add_argument("--crop-only", action="store_true", help="只算变化单元的裁剪 VUS（跳过全量）")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--stems", default=None, help="逗号分隔的显式 stems（冒烟用，不做长度排序/续跑过滤）")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    crop_only = args.crop_only
    out_path = OUT_DIR / ("corrected_crop_results.jsonl" if crop_only else "corrected_results.jsonl")
    ref = pd.read_csv(REF_CSV)
    if args.stems:
        files = args.stems.split(",")
    else:
        done = set()
        if out_path.exists():
            for line in open(out_path, encoding="utf-8"):
                if line.strip():
                    done.add(json.loads(line)["file"])
        length = pd.read_csv(LEN_CSV)
        files = [c.stem for c in sorted(A.TSB_CACHE.glob("*.npz")) if c.stem not in done]
        files = sorted(files, key=lambda s: -int(length.loc[length["file"] == s, "n_points"].iloc[0]))
        if args.limit:
            files = files[:args.limit]
    want_crop = "crop" if args.crop_only else (True if args.with_crop else False)
    print(f"to process: {len(files)} (stems_mode={bool(args.stems)}, crop={want_crop})", flush=True)
    t0 = time.time()
    jobs = []
    for stem in files:
        sw = int(float(ref.loc[ref["file"] == stem, "meta__sw"].iloc[0]))
        jobs.append((stem, sw, want_crop))
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(series_work, j): j[0] for j in jobs}
        with open(out_path, "a", encoding="utf-8") as fh:
            for k, fut in enumerate(as_completed(futs)):
                stem = futs[fut]
                try:
                    row = fut.result()
                except Exception as exc:
                    row = {"file": stem, "error": f"{type(exc).__name__}:{exc}"}
                fh.write(json.dumps(row) + "\n")
                if (k + 1) % 20 == 0:
                    fh.flush()
                    print(f"+{k+1}/{len(files)} ({time.time()-t0:.0f}s)", flush=True)
    print(f"saved {out_path} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
