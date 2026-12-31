"""Re-score cached R041/R043 representations with a causal, capacity-respecting state.

This is a new deterministic replay. It does not overwrite historical CSV files.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(os.environ.get("ADRD_REPO", Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get("ADRD_DATA", ROOT / "data"))
sys.path.insert(0, str(ROOT / "legacy"))
import m4_r041_timescale as r041  # noqa: E402
import m4_r043_capacity as r043  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results" / "memory_replay"
OUT.mkdir(parents=True, exist_ok=True)


def replay(rep: np.ndarray, starts: np.ndarray, labels: np.ndarray, prefill_end: int,
           W: int, stride: int, C: int, suite: str, rep_name: str, file: str,
           seed: int, duration: int, drift: str = "unknown",
           calibration_memory_ids: np.ndarray | None = None) -> list[dict]:
    win_anom = np.array([labels[int(st):int(st) + W].any() for st in starts], dtype=bool)
    mem_idx = np.flatnonzero(starts + W <= prefill_end)
    init_ids = mem_idx[-C:]
    mem0 = [(int(i), rep[i]) for i in init_ids]
    initial_contam = float(np.mean([win_anom[i] for i in init_ids])) if len(init_ids) else np.nan
    calib_ids = init_ids if calibration_memory_ids is None else calibration_memory_ids
    calib_mem = [(int(i), rep[i]) for i in calib_ids]
    calib = np.array([r041.knn(rep[t], calib_mem) for t in mem_idx])
    threshold = float(np.quantile(calib, .95)) + 1e-12 if len(calib) else np.nan
    beta = float(np.median(calib) * 2.0) if len(calib) else np.nan
    first_eval = int(mem_idx[-1] + 1) if len(mem_idx) else 0
    segments = r041.segments(labels)
    rows = []
    for policy in ("static", "rolling", "beta"):
        mem = list(mem0)
        scores = np.full(len(rep), np.nan)
        q_pre = np.full(len(rep), np.nan)
        q_post = np.full(len(rep), np.nan)
        admitted = np.zeros(len(rep), dtype=bool)
        occupancy = np.full(len(rep), np.nan)
        span = np.full(len(rep), np.nan)
        for t in range(first_eval, len(rep)):
            scores[t] = r041.knn(rep[t], mem)
            q_pre[t] = float(np.mean([win_anom[i] for i, _ in mem])) if mem else np.nan
            occupancy[t] = len(mem)
            span[t] = (t - mem[0][0]) * stride if mem else np.nan
            do_write = policy == "rolling" or (policy == "beta" and scores[t] <= beta)
            admitted[t] = do_write
            if do_write:
                mem.append((int(t), rep[t]))
                if len(mem) > C:
                    mem.pop(0)
            q_post[t] = float(np.mean([win_anom[i] for i, _ in mem])) if mem else np.nan
        for segment_id, (a, b) in enumerate(segments):
            ids = r041.seg_windows(starts, a, b)
            valid_ids = ids[ids >= first_eval]
            if len(valid_ids) < 2:
                continue
            half = len(valid_ids) // 2
            tail = valid_ids[half:]
            seg_L = int(b - a + 1)
            n_admitted = int(admitted[valid_ids].sum())
            rows.append({
                "suite": suite, "file": file, "segment_id": segment_id,
                "segment_start": int(a), "segment_end_exclusive": int(b + 1),
                "seed": seed, "drift": drift,
                "duration": seg_L, "representation": rep_name, "policy": policy,
                "W": W, "stride": stride, "C": C, "k": 5,
                "prefill_boundary": prefill_end, "prefill_windows": len(mem_idx),
                "initial_memory_size": len(init_ids),
                "calibration_memory_size": len(calib_mem),
                "initial_anomalous_entries": int(sum(win_anom[i] for i in init_ids)),
                "initial_contamination": initial_contam,
                "first_evaluated_window": first_eval,
                "anomaly_overlapping_windows_total": len(ids),
                "anomaly_overlapping_windows_evaluated": len(valid_ids),
                "admitted_anomalous_windows": n_admitted,
                "admitted_anomalous_window_fraction": n_admitted / max(len(valid_ids), 1),
                "rho_m": seg_L / (C * stride), "rho_w": seg_L / W,
                "segment_mean_contamination_pre": float(np.nanmean(q_pre[valid_ids])),
                "segment_mean_contamination_post": float(np.nanmean(q_post[valid_ids])),
                "tail_recall": float(np.mean(scores[tail] > threshold)),
                "write_rate_after_prefill": float(admitted[first_eval:].mean()) if first_eval < len(rep) else np.nan,
                "effective_span_at_event_end_points": float(span[valid_ids[-1]]),
                "detection_threshold": threshold, "write_threshold_beta": beta,
                "mapping_for_vus_not_computed": "n/a; this replay reports window/memory metrics only",
            })
    return rows


def replay_r041():
    rows = []
    v2 = DATA / "synthetic" / "v2"
    v2c = DATA / "synthetic" / "v2_latents"
    for f in sorted(v2c.glob("*.npz")):
        stream = v2 / f.name
        if not stream.exists() or f.stem.startswith(("none_none", "settle_none")):
            continue
        with np.load(stream, allow_pickle=False) as s, np.load(f, allow_pickle=False) as z:
            labels, values = s["anomaly_label"], s["values"]
            lat, starts = z["lat"], z["starts"].astype(int)
            if len(labels) != 4096:
                continue
            duration = 0
            reps = {"moment": lat.mean(axis=1), "raw": r041.raw_rep(values)[0]}
            for rep_name, rep in reps.items():
                for C in r041.C_GRID:
                    rows.extend(replay(rep, starts, labels, 1024, 512, 32, C,
                                       "R041 v2 Duration-Drift", rep_name, f.stem,
                                       int(s["seed"]), duration, str(s["drift"])))
    v4b = DATA / "synthetic" / "v4b"
    v4bc = DATA / "synthetic" / "v4b_latents"
    for f in sorted(v4bc.glob("*.npz")):
        with np.load(v4b / f.name, allow_pickle=False) as s, np.load(f, allow_pickle=False) as z:
            labels, values = s["b_label"], s["values"]
            lat, starts = z["lat"], z["starts"].astype(int)
            duration = int(s["dur"])
            reps = {"moment": lat.mean(axis=1), "raw": r041.raw_rep(values)[0]}
            for rep_name, rep in reps.items():
                for C in r041.C_GRID:
                    rows.extend(replay(rep, starts, labels, 768, 512, 32, C,
                                       "R041 v4b Long-Duration", rep_name, f.stem,
                                       int(s["seed"]), duration, "none"))
    return pd.DataFrame(rows)


def replay_r043():
    rows = []
    suite = DATA / "synthetic" / "v6"
    cache = DATA / "synthetic" / "v6_latents"
    has_cache = cache.exists() and any(cache.glob("*.npz"))
    if has_cache:
        return None
    # R043 used only raw and statistical features, so rebuild those deterministically from values.
    for f in sorted(suite.glob("*.npz")):
        with np.load(f, allow_pickle=False) as s:
            values, labels = s["values"], s["b_label"]
            duration, seed = int(s["dur"]), int(s["seed"])
            starts = np.arange((len(values) - 512) // 32 + 1) * 32
            raw = r043.build_reps(values)["raw"]
            reps = r043.build_reps(values)
            for rep_name, rep in reps.items():
                for C in r043.C_GRID:
                    rows.extend(replay(rep, starts, labels, 16 * 32 + 512 - 32, 512, 32, C,
                                       "R043 v6 Capacity Confirmation", rep_name, f.stem,
                                       seed, duration, "periodic-step",
                                       calibration_memory_ids=np.arange(16)))
    return pd.DataFrame(rows)


def main():
    p41 = OUT / "causal_capacity_respecting_R041_replay.csv"
    p43 = OUT / "causal_capacity_respecting_R043_replay_fixed_original_calibration.csv"
    new41 = pd.read_csv(p41) if p41.exists() else replay_r041()
    new41.to_csv(p41, index=False)
    new43 = pd.read_csv(p43) if p43.exists() else replay_r043()
    if new43 is not None:
        new43.to_csv(p43, index=False)
        # Directly align new states with the historically stored proxy contamination.
        old43 = pd.read_csv(ROOT / "legacy" / "results" / "r043_p1_capacity.csv")
        old43 = old43.rename(columns={"rep": "representation"})
        merged = new43.merge(old43, on=["file","seed","representation","policy","C"], suffixes=("_causal","_historical"), validate="one_to_one")
        merged.to_csv(OUT / "R043_historical_vs_causal_replay.csv", index=False)
    # Predictor summaries for causal-memory states (same suite rows per target).
    pred_rows = []
    for df in [new41] + ([new43] if new43 is not None else []):
        rolling = df[df.policy.eq("rolling")]
        for (suite, rep), g in rolling.groupby(["suite","representation"]):
            y = g.segment_mean_contamination_post.to_numpy(float)
            xs = {"log_rho_m": np.log(g.rho_m.to_numpy(float)),
                  "log_L": np.log(g.duration.to_numpy(float)),
                  "log_anomaly_overlapping_window_count_over_C": np.log(
                      np.maximum(g.admitted_anomalous_windows.to_numpy(float), 1) / g.C.to_numpy(float))}
            for name, x in xs.items():
                mask = np.isfinite(x) & np.isfinite(y)
                if mask.sum() < 3 or np.std(x[mask]) == 0 or np.std(y[mask]) == 0:
                    continue
                lr = stats.linregress(x[mask], y[mask])
                pred_rows.append({"suite":suite,"representation":rep,"predictor":name,
                                  "n_rows":int(mask.sum()),"n_unique_streams":int(g.loc[mask,"file"].nunique()),
                                  "pearson_r":lr.rvalue,"spearman_rho":stats.spearmanr(x[mask],y[mask]).statistic,
                                  "linear_r2":lr.rvalue**2})
    pd.DataFrame(pred_rows).to_csv(OUT / "causal_replay_predictors.csv", index=False)
    print("R041 corrected replay", new41.shape)
    if new43 is not None: print("R043 corrected replay", new43.shape)
    print(pd.DataFrame(pred_rows).to_string(index=False))


if __name__ == "__main__":
    main()
