"""S4 Correction — 修正映射下的 warm-up 敏感性合并。

合并规则（按单元）：
- 变化单元：裁剪 VUS = corrected_crop_results.jsonl 的 __crop；全序列 = corrected_results.jsonl 的修正 VUS。
- 未变化单元：复用原 warm-up 结果（warmup_cropped_fixed.jsonl 的裁剪值 + R042 全序列）。
输出：CORRECTED_WARMUP.csv（逐 detector：修正口径的原始/裁剪 forward、retro、delta、inflation 变化）。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "refine-logs" / "section4_corrected"
SUP = ROOT / "refine-logs" / "section4_supplementary"
REF = pd.read_csv(ROOT / "refine-logs" / "r042_p0_audit2_per_series.csv").set_index("file")

WINDOW_CFGS = ("static_knn", "frozen_anchor", "rolling_knn", "memstream_beta",
               "raw_static_knn", "raw_rolling_knn")
POINT_CFGS = ("sliding_variance", "rolling_zscore")
CELLS = ([(c, "causal") for c in WINDOW_CFGS] + [(c, "symmetric") for c in WINDOW_CFGS]
         + [(c, "pointwise") for c in POINT_CFGS])


def load_jsonl(path):
    rows = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if "error" not in r:
            rows[r["file"]] = r  # 同文件多行时取最后一行
    return rows


def main():
    full = load_jsonl(OUT / "corrected_results.jsonl")
    crop = load_jsonl(OUT / "corrected_crop_results.jsonl")
    orig_crop = load_jsonl(SUP / "warmup_cropped_fixed.jsonl")

    rows = []
    for name, mapping in CELLS:
        key = f"{name}__{mapping}"
        ok_full, ok_crop = [], []
        o_full, o_crop, c_full, c_crop = [], [], [], []
        for f in REF.index:
            if f not in full:
                continue
            ch = bool(full[f].get(f"{key}__changed"))
            o_full.append(float(REF.loc[f, key]))
            c_full.append(float(full[f][key]) if ch else float(REF.loc[f, key]))
            if f in orig_crop:
                ov = orig_crop[f].get(key)
                ov = float(ov) if ov is not None else np.nan
            else:
                ov = np.nan
            o_crop.append(ov)
            cv = crop.get(f, {}).get(f"{key}__crop")
            if cv is None and not ch:
                cv = ov  # 未变化单元：分数逐位一致，修正裁剪值 = 原裁剪值（合法复用，非插补）
            c_crop.append(float(cv) if cv is not None else np.nan)  # 变化单元缺失不代入，配对掩码排除
        o_full = np.array(o_full); c_full = np.array(c_full)
        o_crop = np.array(o_crop); c_crop = np.array(c_crop)
        m = ~(np.isnan(o_crop) | np.isnan(c_crop))
        rows.append({
            "config": name, "mapping": mapping, "n_pairs": int(m.sum()),
            "mean_full_orig": o_full[m].mean(), "mean_full_corr": c_full[m].mean(),
            "mean_crop_orig": o_crop[m].mean(), "mean_crop_corr": c_crop[m].mean(),
            "delta_crop_orig": (o_crop[m] - o_full[m]).mean(),
            "delta_crop_corr": (c_crop[m] - c_full[m]).mean(),
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "CORRECTED_WARMUP.csv", index=False)
    print(df.round(4).to_string(index=False))

    # 修正口径的 inflation 变化（6 窗口配置）
    print("\n--- corrected-mapping inflation, full vs cropped ---")
    for name in WINDOW_CFGS:
        f_c = df[(df["config"] == name) & (df["mapping"] == "causal")].iloc[0]
        f_s = df[(df["config"] == name) & (df["mapping"] == "symmetric")].iloc[0]
        inf_full = (f_s["mean_full_corr"] - f_c["mean_full_corr"]) / f_c["mean_full_corr"] * 100
        inf_crop = (f_s["mean_crop_corr"] - f_c["mean_crop_corr"]) / f_c["mean_crop_corr"] * 100
        print(f"  {name}: inflation full {inf_full:.1f}% -> cropped {inf_crop:.1f}% ({inf_crop-inf_full:+.1f}pp)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
