"""S4 Correction — 修正后事件级统计合并。

对 corrected_results.jsonl 中 causal 单元发生变化的 (series, config)：
用修正分数重算逐事件延迟/漏检（per_event 已存，-1=漏检），替换 EVENT_DETECTION_PER_EVENT.csv
中对应行；未变化单元复用原行。重聚合输出 CORRECTED_EVENT_STATISTICS.csv（口径与
EVENT_DETECTION_STATISTICS.csv 一致）。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "legacy" / "results" / "section4_corrected"
SUP = ROOT / "legacy" / "results" / "section4_supplementary"
WINDOW_CFGS = ("static_knn", "frozen_anchor", "rolling_knn", "memstream_beta",
               "raw_static_knn", "raw_rolling_knn")
POINT_CFGS = ("sliding_variance", "rolling_zscore")
ALL = WINDOW_CFGS + POINT_CFGS


def main():
    orig = pd.read_csv(SUP / "EVENT_DETECTION_PER_EVENT.csv")
    rows = [json.loads(l) for l in open(OUT / "corrected_results.jsonl", encoding="utf-8") if l.strip()]
    new = []
    for r in rows:
        if "error" in r:
            continue
        for cfg in WINDOW_CFGS:
            key = f"{cfg}__causal"
            if not r.get(f"{key}__changed"):
                continue
            pe = r.get(f"{key}__per_event")
            if pe is None:
                continue
            for k, d in enumerate(pe):
                new.append({"file": r["file"], "config": cfg, "event_id": k,
                            "delay_points": int(d) if d >= 0 else "", "detected": int(d >= 0)})
    print(f"corrected per-event rows: {len(new)}")
    newdf = pd.DataFrame(new)
    # 替换：删除原行中 (file,config) ∈ 新集合，再并入
    keys = set(zip(newdf["file"], newdf["config"]))
    mask = ~pd.Series(list(zip(orig["file"], orig["config"]))).isin(keys)
    merged = pd.concat([orig[mask.values], newdf], ignore_index=True)
    print(f"merged rows: {len(merged)} (orig {len(orig)})")

    # 重聚合（与 EVENT_DETECTION_STATISTICS.csv 同口径）
    stats = []
    files = sorted(orig["file"].unique())
    for cfg in ALL:
        g = merged[merged["config"] == cfg]
        total = len(g)
        det = int(g["detected"].sum())
        miss = total - det
        delays = g.loc[g["detected"].astype(bool), "delay_points"].astype(float)
        per_series = []
        miss_rate, n_no_event, n_zero_det = [], 0, 0
        for f in files:
            sub = g[g["file"] == f]
            if len(sub) == 0:
                n_no_event += 1
                continue
            d = sub[sub["detected"].astype(bool)]["delay_points"].astype(float)
            per_series.append(float(d.mean()) if len(d) else np.nan)
            miss_rate.append(float((~sub["detected"].astype(bool)).mean()))
            if not sub["detected"].astype(bool).any():
                n_zero_det += 1
        stats.append({
            "config": cfg, "n_series_with_events": len(files) - n_no_event,
            "total_events": total, "detected_events": det, "missed_events": miss,
            "micro_missed_fraction": miss / total if total else np.nan,
            "macro_missed_fraction": float(np.mean(miss_rate)) if miss_rate else np.nan,
            "mean_delay_event_pooled": float(delays.mean()) if len(delays) else np.nan,
            "median_delay_event_pooled": float(delays.median()) if len(delays) else np.nan,
            "p90_delay_event_pooled": float(np.percentile(delays, 90)) if len(delays) else np.nan,
            "mean_delay_macro_per_series": float(np.nanmean(per_series)),
            "n_series_zero_detected_events": n_zero_det,
        })
    sdf = pd.DataFrame(stats)
    sdf.to_csv(OUT / "CORRECTED_EVENT_STATISTICS.csv", index=False)
    print(sdf.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
