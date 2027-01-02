"""Run pilot, full main suite, and prespecified robustness configurations."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1]
DATA = EXP / "data"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from verification_core import (ARMS, calibrate, evaluate, raw_representation, simulate,
                               stats_representation, fast_vus)

MAIN_CONFIG = dict(config_id="original_moment_small", representation="moment_small", capacity=32,
                   k=5, calibration="original_prefix8", tau=.9, horizon=16)
ROBUST_CONFIGS = [
    dict(config_id="stats", representation="stats", capacity=32, k=5, calibration="original_prefix8", tau=.9, horizon=16),
    dict(config_id="raw", representation="raw", capacity=32, k=5, calibration="original_prefix8", tau=.9, horizon=16),
    dict(config_id="capacity16", representation="moment_small", capacity=16, k=5, calibration="original_prefix8", tau=.9, horizon=16),
    dict(config_id="capacity64", representation="moment_small", capacity=64, k=5, calibration="original_prefix8", tau=.9, horizon=16),
    dict(config_id="k3", representation="moment_small", capacity=32, k=3, calibration="original_prefix8", tau=.9, horizon=16),
    dict(config_id="calibration_R16", representation="moment_small", capacity=32, k=5, calibration="separated_R16", tau=.9, horizon=16),
    dict(config_id="calibration_R32", representation="moment_small", capacity=32, k=5, calibration="separated_R32", tau=.9, horizon=16),
    dict(config_id="horizon4", representation="moment_small", capacity=32, k=5, calibration="original_prefix8", tau=.9, horizon=4),
    dict(config_id="horizon32", representation="moment_small", capacity=32, k=5, calibration="original_prefix8", tau=.9, horizon=32),
    dict(config_id="tau075", representation="moment_small", capacity=32, k=5, calibration="original_prefix8", tau=.75, horizon=16),
    dict(config_id="tau095", representation="moment_small", capacity=32, k=5, calibration="original_prefix8", tau=.95, horizon=16),
]


def load_representation(stream_id: str, values: np.ndarray, starts: np.ndarray, name: str) -> np.ndarray:
    if name == "moment_small":
        with np.load(DATA / "moment_small_latents" / f"{stream_id}.npz", allow_pickle=False) as z:
            return z["lat"].mean(axis=1)
    if name == "raw":
        return raw_representation(values, starts)
    if name == "stats":
        return stats_representation(values, starts)
    raise ValueError(name)


def safe_records(df: pd.DataFrame) -> np.ndarray:
    columns = {}
    for column in df.columns:
        if pd.api.types.is_numeric_dtype(df[column]):
            values = df[column].to_numpy()
        else:
            values = df[column].map(str).to_numpy()
            width = max(1, max((len(x) for x in values), default=1))
            values = values.astype(f"U{width}")
        columns[column] = values
    out = np.empty(len(df), dtype=[(name, values.dtype) for name, values in columns.items()])
    for name, values in columns.items():
        out[name] = values
    return out


def run_job(job: dict) -> list[dict]:
    stream_id, config, budgets, experiment = job["stream_id"], job["config"], job["budgets"], job["experiment"]
    with np.load(DATA / "streams" / f"{stream_id}.npz", allow_pickle=False) as s:
        values, labels, drift = s["values"], s["anomaly_label"], s["drift_active"]
        metadata = {k: s[k].item() for k in ("duration", "strength", "background", "anomaly_shape", "gamma",
                                              "seed_index", "seed", "event_start", "event_end_exclusive", "drift_start")}
    starts = np.arange((len(values) - 512) // 32 + 1) * 32
    rep = load_representation(stream_id, values, starts, config["representation"])
    threshold, beta, calibration_scores, refs, queries = calibrate(rep, config["calibration"], config["k"])
    results = []
    for budget in budgets:
        traces = {}
        for arm in ARMS:
            window_df, decision_df, audit = simulate(rep, starts, labels, budget, arm, beta, threshold,
                                                     capacity=config["capacity"], k=config["k"],
                                                     tau=config["tau"], horizon=config["horizon"])
            evaluated = evaluate(window_df, decision_df, audit, starts, labels, drift)
            row = {**metadata, **config, **audit, **evaluated,
                   "experiment": experiment, "stream_id": stream_id, "B": budget, "arm": arm,
                   "model_version": "MOMENT-1-small" if config["representation"] == "moment_small" else config["representation"],
                   "calibration_reference_ids": f"{refs[0]}-{refs[-1]}",
                   "calibration_query_ids": f"{queries[0]}-{queries[-1]}",
                   "calibration_score_count": len(calibration_scores)}
            trajectory = EXP / "trajectories" / experiment / config["config_id"] / f"{stream_id}_B{budget}_{arm}.npz"
            trajectory.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(trajectory, windows=safe_records(window_df),
                                decisions=safe_records(decision_df),
                                metadata=np.array(json.dumps(row, default=lambda x: x.item() if isinstance(x, np.generic) else str(x))))
            row["trajectory_path"] = trajectory.relative_to(EXP).as_posix()
            results.append(row)
            traces[arm] = (window_df, audit)
        if traces["A_no_verification"][1]["actual_queries"] != 0:
            raise AssertionError("A queried")
        for key in ("query_candidate_indices", "actual_queries", "scheduled_query_opportunities"):
            if traces["B_verification_no_propagation"][1][key] != traces["C_matched_query_propagation"][1][key]:
                raise AssertionError((stream_id, budget, key, "B/C mismatch"))
        b_answers = traces["B_verification_no_propagation"][0].query_answer
        c_answers = traces["C_matched_query_propagation"][0].query_answer
        if not b_answers.equals(c_answers):
            raise AssertionError((stream_id, budget, "feedback mismatch"))
        if not all(r["event_internal_evaluable"] for r in results[-3:]):
            raise AssertionError((stream_id, budget, "strict event not evaluable"))
    return results


def validate_vus() -> pd.DataFrame:
    from TSB_AD.evaluation.basic_metrics import generate_curve
    rng = np.random.default_rng(20270102)
    rows = []
    for n in (512, 1024):
        y = np.zeros(n, int)
        y[n // 3:n // 3 + 64] = 1
        for kind in ("random", "ties"):
            scores = rng.random(n) if kind == "random" else rng.integers(0, 4, n).astype(float)
            official = float(generate_curve(y, scores, 64, "opt", 250)[-1])
            optimized = fast_vus(y, scores, 64)
            rows.append({"n": n, "kind": kind, "official": official, "optimized": optimized,
                         "absolute_error": abs(official - optimized)})
    result = pd.DataFrame(rows)
    assert result.absolute_error.max() < 1e-10
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("pilot", "main", "robust", "all"), required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    params = pd.read_csv(DATA / "STREAM_GENERATION_PARAMETERS.csv")
    all_ids = sorted(params.stream_id)
    pilot_ids = json.loads((DATA / "PILOT_STREAM_IDS.json").read_text(encoding="utf-8"))
    robust_ids = sorted(params[params.robustness_selected].stream_id)
    jobs = []
    if args.mode in ("pilot", "main", "all"):
        ids = pilot_ids if args.mode == "pilot" else all_ids
        if args.limit:
            ids = ids[:args.limit]
        experiment = "pilot_main" if args.mode == "pilot" else "main"
        jobs += [dict(stream_id=s, config=MAIN_CONFIG, budgets=(4, 8, 16), experiment=experiment) for s in ids]
    if args.mode in ("pilot", "robust", "all"):
        ids = pilot_ids[:1] if args.mode == "pilot" else robust_ids
        if args.limit and args.mode != "pilot":
            ids = ids[:args.limit]
        experiment = "pilot_robust" if args.mode == "pilot" else "robust"
        jobs += [dict(stream_id=s, config=c, budgets=(8,), experiment=experiment) for s in ids for c in ROBUST_CONFIGS]
    if args.mode == "pilot":
        out = EXP / "PILOT"
        out.mkdir(exist_ok=True)
        validate_vus().to_csv(out / "VUS_EQUIVALENCE.csv", index=False)
        result_file = out / "PILOT_STREAM_LEVEL_RESULTS.csv"
    else:
        result_file = EXP / ("STREAM_LEVEL_RESULTS.csv" if args.mode in ("main", "all") else "ROBUST_STREAM_LEVEL_RESULTS.csv")
    previous = pd.DataFrame()
    if result_file.exists() and args.mode != "pilot":
        previous = pd.read_csv(result_file)
    completed = set(zip(previous.stream_id, previous.config_id)) if len(previous) else set()
    pending = [j for j in jobs if (j["stream_id"], j["config"]["config_id"]) not in completed]
    print(f"mode={args.mode} jobs={len(jobs)} skip_complete_streams={len(jobs)-len(pending)} pending={len(pending)}", flush=True)
    started = time.time()
    new_results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_job, j): j for j in pending}
        for future in as_completed(futures):
            job = futures[future]
            rows = future.result()
            new_results.extend(rows)
            combined = pd.concat([previous, pd.DataFrame(new_results)], ignore_index=True)
            combined.to_csv(result_file, index=False)
            print(f"completed {job['experiment']}/{job['config']['config_id']}/{job['stream_id']} "
                  f"runs={len(rows)} total_new={len(new_results)} elapsed={time.time()-started:.1f}s", flush=True)
    final = pd.concat([previous, pd.DataFrame(new_results)], ignore_index=True)
    final.to_csv(result_file, index=False)
    print(f"saved {len(final)} rows to {result_file}; elapsed={time.time()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
