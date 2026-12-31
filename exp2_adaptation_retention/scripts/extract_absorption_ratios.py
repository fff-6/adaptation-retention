"""Extract the published R021 tail/head ratios from saved score trajectories."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "legacy" / "results" / "r021_p0_2x2.npz"
OUT = Path(__file__).resolve().parent.parent / "results"
LABELS = {"S_roll": "Rolling window-KNN", "S_full": "Frozen anchor",
          "D_full": "Rolling residual x patch scorer"}
z = np.load(SOURCE, allow_pickle=True)
keys = [str(k).split("|") for k in z["traj_keys"]]
rows = []
for cfg, label in LABELS.items():
    for key, values in zip(keys, z["traj_vals"]):
        drift, duration, seed, saved_cfg = key
        values = np.asarray(values, dtype=float)
        if (drift, duration, saved_cfg) != ("settle", "l512", cfg) or len(values) < 4:
            continue
        n_head = len(values) // 2
        head_mean = float(values[:n_head].mean())
        tail_mean = float(values[n_head:].mean())
        ratio = tail_mean / (head_mean + 1e-12)
        rows.append({"configuration": label, "configuration_key": cfg,
                     "drift": drift, "duration": duration, "seed": int(seed),
                     "n_segment_windows": len(values), "n_head_windows": n_head,
                     "n_tail_windows": len(values) - n_head,
                     "head_mean_score": head_mean, "tail_mean_score": tail_mean,
                     "denominator_epsilon": 1e-12, "absorption_ratio": ratio,
                     "threshold_used_for_ratio": "none; ratio is score-only"})
df = pd.DataFrame(rows).sort_values(["configuration", "seed"])
df.to_csv(OUT / "absorption_ratio_seed_level.csv", index=False)
summary = df.groupby("configuration").absorption_ratio.agg(
    n="count", median="median", mean="mean", minimum="min", maximum="max").reset_index()
summary.to_csv(OUT / "absorption_ratio_summary.csv", index=False)
print(summary.to_string(index=False))
print("minimum head mean", df.loc[df.head_mean_score.idxmin(), ["configuration", "seed", "head_mean_score", "tail_mean_score", "absorption_ratio"]].to_dict())
