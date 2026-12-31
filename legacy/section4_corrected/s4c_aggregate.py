"""S4 Correction — 修正结果聚合。

输入：corrected_results.jsonl（变化单元=修正 VUS；未变化单元=None，回退 R042 CSV）
输出：CORRECTED_BENCHMARK_RESULTS.csv / CORRECTED_PER_SERIES_RESULTS.csv /
      CORRECTED_RANKINGS.csv + 终端表格（排名、Wilcoxon、win rate、记忆层与交互更新、stride 再相关）
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "legacy" / "results" / "section4_corrected"
REF = pd.read_csv(ROOT / "legacy" / "results" / "r042_p0_audit2_per_series.csv").set_index("file")
LEN = pd.read_csv(ROOT / "legacy" / "results" / "section4_supplementary" / "EFFECTIVE_STRIDE_PER_SERIES.csv").set_index("file")

WINDOW_CFGS = ("static_knn", "frozen_anchor", "rolling_knn", "memstream_beta",
               "raw_static_knn", "raw_rolling_knn")
POINT_CFGS = ("sliding_variance", "rolling_zscore")
TWO_BY_TWO = ("static_knn", "frozen_anchor", "raw_static_knn")


def load():
    rows = [json.loads(l) for l in open(OUT / "corrected_results.jsonl", encoding="utf-8") if l.strip()]
    df = pd.DataFrame(rows).set_index("file")
    return df


def cell(df, name, mapping):
    """返回 (corrected, original, changed) 三个 350 维数组（未变化单元回退 R042 CSV）。"""
    key = f"{name}__{mapping}"
    orig = REF[f"{name}__{mapping}"].astype(float)
    corr = orig.copy()
    changed = np.zeros(len(orig), dtype=bool)
    if key in df.columns:
        for f in df.index:
            v = df.loc[f, key]
            if pd.notna(v):
                corr.loc[f] = float(v)
                changed[orig.index.get_loc(f)] = bool(df.loc[f, f"{key}__changed"])
    return corr, orig, changed


def main():
    df = load()
    print(f"loaded {len(df)} series rows")
    bench = []
    per_series = REF[["static_knn__causal"]].copy()
    per_series.columns = ["_drop"]
    per_series = per_series.drop(columns="_drop")
    for name in WINDOW_CFGS:
        cf, of, chf = cell(df, name, "causal")
        cr, orr, chr_ = cell(df, name, "symmetric")
        inf_o = (orr.mean() - of.mean()) / of.mean() * 100
        inf_c = (cr.mean() - cf.mean()) / cf.mean() * 100
        d_f = cf - of
        w = sps.wilcoxon(d_f)
        bench.append({
            "detector": name,
            "orig_forward": of.mean(), "corrected_forward": cf.mean(),
            "orig_retro": orr.mean(), "corrected_retro": cr.mean(),
            "corrected_inflation_pct": inf_c, "orig_inflation_pct": inf_o,
            "n_affected_series": int(chf.sum() | chr_.sum()),
            "n_affected_causal": int(chf.sum()), "n_affected_symmetric": int(chr_.sum()),
            "wilcoxon_p_fwd": w.pvalue,
            "win_rate_fwd": float((cf > of).mean()),
            "mean_abs_delta_fwd": float(np.abs(d_f).mean()),
            "max_abs_delta_fwd": float(np.abs(d_f).max()),
        })
        for key, arr in ((f"c_{name}__causal", cf), (f"c_{name}__symmetric", cr)):
            per_series[key] = arr.values
        per_series[f"d_{name}__causal"] = d_f.values
    for name in POINT_CFGS:
        o = REF[f"{name}__pointwise"].astype(float)
        bench.append({"detector": name, "orig_forward": o.mean(), "corrected_forward": o.mean(),
                      "orig_retro": np.nan, "corrected_retro": np.nan,
                      "corrected_inflation_pct": np.nan, "orig_inflation_pct": np.nan,
                      "n_affected_series": 0, "n_affected_causal": 0, "n_affected_symmetric": 0,
                      "wilcoxon_p_fwd": np.nan, "win_rate_fwd": np.nan,
                      "mean_abs_delta_fwd": 0.0, "max_abs_delta_fwd": 0.0})
    bdf = pd.DataFrame(bench)
    bdf.to_csv(OUT / "CORRECTED_BENCHMARK_RESULTS.csv", index=False)
    per_series.to_csv(OUT / "CORRECTED_PER_SERIES_RESULTS.csv")
    print(bdf.round(4).to_string(index=False))

    # 修正后排名
    ranks = {}
    for name in WINDOW_CFGS:
        cf, _, _ = cell(df, name, "causal")
        cr, _, _ = cell(df, name, "symmetric")
        ranks[name] = (cf.mean(), cr.mean())
    fwd_r = sps.rankdata([-ranks[c][0] for c in WINDOW_CFGS])
    ret_r = sps.rankdata([-ranks[c][1] for c in WINDOW_CFGS])
    rho = sps.spearmanr(fwd_r, ret_r).statistic
    print("\ncorrected forward ranking:", ", ".join(f"{c}=#{int(r)}" for c, r in zip(WINDOW_CFGS, fwd_r)))
    print("corrected retro ranking:  ", ", ".join(f"{c}=#{int(r)}" for c, r in zip(WINDOW_CFGS, ret_r)))
    print(f"Spearman(fwd, retro) corrected = {rho:.4f} (original 0.600000)")
    rdf = pd.DataFrame({"detector": WINDOW_CFGS, "corrected_forward_rank": fwd_r,
                        "corrected_retro_rank": ret_r,
                        "corrected_forward_vus": [ranks[c][0] for c in WINDOW_CFGS],
                        "corrected_retro_vus": [ranks[c][1] for c in WINDOW_CFGS]})
    rdf.to_csv(OUT / "CORRECTED_RANKINGS.csv", index=False)

    # 记忆层主效应与交互（修正值；symmetric 仅 raw_static 变化，causal 全变）
    print("\n--- memory-layer (oracle - causal) under corrected values ---")
    for cfg in TWO_BY_TWO:
        cc, _, _ = cell(df, cfg, "causal")
        oc, _, _ = cell(df, f"{cfg}_oracle", "causal")
        cs, _, _ = cell(df, cfg, "symmetric")
        os_, _, _ = cell(df, f"{cfg}_oracle", "symmetric")
        inf_cau = (oc.mean() - cc.mean()) / cc.mean() * 100
        inf_sym = (os_.mean() - cs.mean()) / cs.mean() * 100
        inter = os_.mean() - cs.mean() - oc.mean() + cc.mean()
        print(f"  {cfg}: mem-inflation causal {inf_cau:+.1f}% | symmetric {inf_sym:+.1f}% | interaction {inter:+.4f}")

    # stride 再相关（corrected per-series inflation）
    print("\n--- stride vs corrected mapping inflation ---")
    srows = []
    for name in WINDOW_CFGS:
        cf, _, _ = cell(df, name, "causal")
        cr, _, _ = cell(df, name, "symmetric")
        rel = (cr - cf) / cf * 100
        eff = LEN["effective_stride"].reindex(cf.index)
        r, p = sps.spearmanr(eff, rel)
        srows.append({"detector": name, "spearman_stride_vs_corrected_inflation": r, "p": p})
    sdf = pd.DataFrame(srows)
    print(sdf.round(4).to_string(index=False))
    sdf.to_csv(OUT / "CORRECTED_STRIDE_CORRELATION.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
