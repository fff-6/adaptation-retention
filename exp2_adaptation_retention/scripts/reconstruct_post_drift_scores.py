"""Reconstruct R045 score distributions from saved synthetic signals (no encoder)."""
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("ADRD_REPO", Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get("ADRD_DATA", ROOT / "data"))
sys.path.insert(0, str(ROOT / "legacy"))
import m4_r045_drift_scale as r045  # noqa: E402

SUITE = ROOT / "data" / "synthetic" / "v7"
OUT = Path(__file__).resolve().parent.parent / "results"
rows, score_rows = [], []
for f in sorted(SUITE.glob("*.npz")):
    with np.load(f, allow_pickle=False) as s:
        values, labels = s["values"], s["anomaly_label"]
        trans = int(s["trans"])
        variant, seed = str(s["variant"]), int(s["seed"])
        starts = np.arange((len(values) - r045.WINDOW) // r045.STRIDE + 1) * r045.STRIDE
        reps = r045.build_reps(values)
        mem_idx = np.where(starts + r045.WINDOW <= r045.BASELINE)[0]
        post = np.array([i for i, st in enumerate(starts)
                         if st >= r045.BASELINE + trans + 8 * r045.STRIDE
                         and not labels[st:st + r045.WINDOW].any()], dtype=int)
        for rep_name, rep in reps.items():
            mem0 = list(rep[mem_idx][-r045.C:])
            calib = np.array([r045.knn(rep[t], mem0) for t in mem_idx], dtype=float)
            threshold = float(np.quantile(calib, .95)) + 1e-12
            for policy in ("static", "rolling"):
                mem = list(mem0)
                scores = np.zeros(len(rep), dtype=float)
                for t in range(len(rep)):
                    scores[t] = r045.knn(rep[t], mem)
                    if policy == "rolling":
                        mem.append(rep[t])
                        if len(mem) > r045.C:
                            mem.pop(0)
                post_scores = scores[post]
                fpr = float(np.mean(post_scores > threshold)) if len(post_scores) else np.nan
                cal_mean = float(np.mean(calib))
                cal_median = float(np.median(calib))
                post_mean = float(np.mean(post_scores)) if len(post_scores) else np.nan
                post_median = float(np.median(post_scores)) if len(post_scores) else np.nan
                rows.append({"file": f.stem, "variant": variant, "transition_length": trans,
                             "seed": seed, "representation": rep_name, "memory_policy": policy,
                             "window": r045.WINDOW, "stride": r045.STRIDE, "capacity": r045.C,
                             "k": r045.K, "prefill_window_count": len(mem_idx),
                             "prefill_memory_size": len(mem0), "threshold": threshold,
                             "calibration_score_count": len(calib), "calibration_score_mean": cal_mean,
                             "calibration_score_median": cal_median,
                             "calibration_score_q95": float(np.quantile(calib, .95)),
                             "post_drift_normal_window_count": len(post),
                             "post_drift_score_mean": post_mean, "post_drift_score_median": post_median,
                             "post_drift_score_q05": float(np.quantile(post_scores, .05)) if len(post_scores) else np.nan,
                             "post_drift_score_q95": float(np.quantile(post_scores, .95)) if len(post_scores) else np.nan,
                             "post_drift_fpr": fpr,
                             "inflation_post_mean_over_calibration_mean": post_mean / (cal_mean + 1e-12) if len(post_scores) else np.nan,
                             "inflation_post_median_over_calibration_median": post_median / (cal_median + 1e-12) if len(post_scores) else np.nan,
                             "mapping": "window scores; FPR on post-drift normal windows; no VUS mapping"})
                for t in range(len(scores)):
                    score_rows.append({"file": f.stem, "variant": variant, "transition_length": trans,
                                       "seed": seed, "representation": rep_name, "memory_policy": policy,
                                       "window_index": t, "window_start": int(starts[t]),
                                       "window_end_inclusive": int(starts[t] + r045.WINDOW - 1),
                                       "score": float(scores[t]), "threshold": threshold,
                                       "calibration_window": bool(t in set(mem_idx)),
                                       "post_drift_normal_window": bool(t in set(post)),
                                       "window_any_anomaly": bool(labels[starts[t]:starts[t] + r045.WINDOW].any())})

pd.DataFrame(rows).to_csv(OUT / "post_drift_score_distributions.csv", index=False)
pd.DataFrame(score_rows).to_csv(OUT / "post_drift_window_scores.csv", index=False)
print(pd.DataFrame(rows).groupby(["variant","representation","memory_policy"]).agg(
    n=("post_drift_fpr","count"), fpr=("post_drift_fpr","mean"),
    inflation_mean=("inflation_post_mean_over_calibration_mean","median"),
    inflation_median=("inflation_post_median_over_calibration_median","median")).round(4).to_string())
