"""Run the frozen Section 5.5 calibration mechanism controls (CPU, no encoder)."""
from __future__ import annotations

import hashlib
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
OUT = HERE.parents[1]
WORKSPACE = HERE.parents[3]
DATA = WORKSPACE / "data"
sys.path.insert(0, str(HERE.parent))
from strict_metrics import (evaluate_shared_event, forward_scores, internal_partitions,
                            original_partitions, overlap_ids)

W = 512
SEEDS = list(range(60, 80))
KS = (1, 3, 4, 5, 7)
RESULTS: list[dict] = []
DISTANCES: list[dict] = []
ORIGINAL_CHECKS: list[dict] = []


def raw_representations(values: np.ndarray, stride: int) -> tuple[np.ndarray, np.ndarray]:
    starts = np.arange((len(values) - W) // stride + 1) * stride
    windows = values[starts[:, None] + np.arange(W)[None, :]]
    rep = (windows - windows.mean(axis=1, keepdims=True)) / (windows.std(axis=1, keepdims=True) + 1e-8)
    return rep, starts


def normalized(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def distances(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return 1.0 - normalized(query) @ normalized(reference).T


def rolling(rep: np.ndarray, initial: list[int], first_eval: int, labels: np.ndarray,
            starts: np.ndarray, k: int, capacity: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mem = list(initial)
    scores = np.full(len(rep), np.nan)
    qpre = np.full(len(rep), np.nan)
    qpost = np.full(len(rep), np.nan)
    anyhit = np.array([labels[s:s + W].any() for s in starts])
    for t in range(first_eval, len(rep)):
        d = distances(rep[t:t + 1], rep[np.asarray(mem)])[0]
        scores[t] = np.sort(d)[min(k, len(d)) - 1]
        qpre[t] = float(anyhit[mem].mean())
        mem = (mem + [t])[-capacity:]
        qpost[t] = float(anyhit[mem].mean())
    return scores, qpre, qpost


def make_background(background: str, seed: int, n: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    if background == "original_periodic":
        x = np.sin(2 * np.pi * t / 64) + 0.5 * np.sin(2 * np.pi * 3 * t / 64)
        x = x + 0.05 * rng.normal(size=n)
    elif background == "mixed_periodic":
        x = (np.sin(2 * np.pi * t / 64) + 0.6 * np.sin(2 * np.pi * t / 96 + 0.3)
             + 0.35 * np.sin(2 * np.pi * t / 40 + 1.1))
        x = x + 0.05 * rng.normal(size=n)
    elif background == "nonperiodic_ar1":
        x = np.zeros(n)
        innovations = 0.2 * rng.normal(size=n)
        for i in range(1, n):
            x[i] = 0.95 * x[i - 1] + innovations[i]
    else:
        raise ValueError(background)
    sigma = float(np.std(x[:1024])) + 1e-8
    x[6144:7168] += 3.0 * sigma
    labels = np.zeros(n, dtype=np.uint8)
    labels[6144:7168] = 1
    return x, labels


def phase_name(offset: int) -> str:
    if offset == 0:
        return "same_grid_phase_64"
    if offset == 32:
        return "opposite_grid_phase_64"
    return "other_grid_phase_64"


def evaluate_configuration(*, family: str, background: str, seed: int, stride: int, k: int,
                           reference_size: int, scheme: str, refs: np.ndarray, queries: np.ndarray,
                           rep: np.ndarray, starts: np.ndarray, labels: np.ndarray,
                           scores: np.ndarray, qpre: np.ndarray, qpost: np.ndarray,
                           fixed_original: bool) -> None:
    threshold_eps = 1e-12
    matrix = distances(rep[queries], rep[refs])
    query_starts = starts[queries]
    reference_starts = starts[refs]
    score_ids: list[float] = []
    kth_sources: list[int] = []
    same_counts: list[int] = []
    opposite_counts: list[int] = []
    sorted_full: list[np.ndarray] = []
    kth_self = kth_overlap = 0
    for qi, q in enumerate(queries):
        d = matrix[qi]
        order = np.argsort(d, kind="stable")
        sorted_full.append(d[order])
        excluded = np.flatnonzero(refs != q) if scheme == "self_excluded" else np.arange(len(refs))
        effective = min(k, len(excluded))
        ranked = excluded[np.argsort(d[excluded], kind="stable")]
        source_pos = ranked[effective - 1]
        source_id = int(refs[source_pos])
        kth_sources.append(source_id)
        score_ids.append(float(d[source_pos]))
        offsets = (reference_starts - query_starts[qi]) % 64
        same_counts.append(int(np.sum(offsets[excluded] == 0)))
        opposite_counts.append(int(np.sum(offsets[excluded] == 32)))
        kth_self += int(source_id == q)
        overlap = max(0, min(int(query_starts[qi] + W - 1), int(starts[source_id] + W - 1))
                      - max(int(query_starts[qi]), int(starts[source_id])) + 1)
        kth_overlap += int(overlap > 0)
        if scheme == "original":
            for rank, pos in enumerate(order, start=1):
                rid = int(refs[pos])
                support_overlap = max(0, min(int(query_starts[qi] + W - 1), int(starts[rid] + W - 1))
                                      - max(int(query_starts[qi]), int(starts[rid])) + 1)
                offset = int((starts[rid] - query_starts[qi]) % 64)
                DISTANCES.append({
                    "experiment_family": family, "background": background, "seed": seed, "W": W,
                    "stride": stride, "k": k, "reference_size": reference_size,
                    "calibration_scheme": scheme, "query_id": int(q),
                    "query_start": int(query_starts[qi]), "query_end_inclusive": int(query_starts[qi] + W - 1),
                    "query_available_at": int(query_starts[qi] + W), "reference_id": rid,
                    "reference_start": int(starts[rid]), "reference_end_inclusive": int(starts[rid] + W - 1),
                    "support_overlap_points": support_overlap, "self_match": bool(rid == q),
                    "grid_offset_mod64": offset, "grid_phase": phase_name(offset),
                    "distance": float(d[pos]), "nearest_rank": rank, "is_kth_neighbor": bool(rank == effective),
                })
    calib = np.asarray(score_ids)
    threshold = float(np.quantile(calib, 0.95)) + threshold_eps
    valid = np.isfinite(scores)
    a, b = 1024, 2048
    if not fixed_original:
        a, b = 6144, 7168
        assert np.all(starts[queries] + W <= a)
        assert np.max(starts[refs][:, None] + W - 1) < np.min(starts[queries][None, :])
    rows, eligibility = evaluate_shared_event(starts, labels, a, b, {"rolling": scores},
                                              {"rolling": threshold}, valid, W)
    metrics = {r["metric"]: r for r in rows}
    original_tail = metrics["window_overlap_tail"]
    internal_tail = metrics["event_internal_tail"]
    _, _, internal_ids = internal_partitions(starts, W, a, b, valid)
    overlap = overlap_ids(starts, W, a, b, valid)
    _, original_tail_ids = original_partitions(overlap)
    margin = scores[internal_ids] - threshold if len(internal_ids) else np.array([np.nan])
    anyhit = np.array([labels[s:s + W].any() for s in starts])
    normal_windows = np.flatnonzero(valid & ~anyhit)
    availability = starts + W
    first_eval = int(np.flatnonzero(valid)[0])
    begin = int(availability[first_eval])
    mapped, source = forward_scores(scores, availability, len(labels), valid)
    normal_points = np.flatnonzero((np.arange(len(labels)) >= begin) & (labels == 0) & (source >= 0))
    offsets = (reference_starts[None, :] - query_starts[:, None]) % 64
    kth_offsets = (starts[np.asarray(kth_sources)] - query_starts) % 64
    sorted_matrix = np.stack([np.pad(x, (0, len(refs) - len(x)), constant_values=np.nan) for x in sorted_full])
    def rank_mean(rank: int) -> float:
        return float(np.mean(sorted_matrix[:, rank - 1])) if rank <= len(refs) else np.nan
    result = {
        "experiment_family": family, "background": background, "seed": seed, "W": W, "stride": stride,
        "k": k, "reference_size": reference_size, "calibration_scheme": scheme,
        "fixed_original_trajectory": fixed_original, "event_start": a, "event_end_exclusive": b,
        "n_calibration_queries": len(queries), "query_ids": f"{queries[0]}-{queries[-1]}",
        "reference_ids": f"{refs[0]}-{refs[-1]}",
        "reference_query_support_disjoint": bool(np.max(starts[refs][:, None] + W - 1) < np.min(starts[queries][None, :])),
        "threshold": threshold, "calibration_distance_mean": float(calib.mean()),
        "calibration_distance_median": float(np.median(calib)), "calibration_distance_q95": float(np.quantile(calib, .95)),
        "calibration_distance_min": float(calib.min()), "calibration_distance_max": float(calib.max()),
        "nearest_distance_mean": rank_mean(1), "fourth_distance_mean": rank_mean(4),
        "fifth_distance_mean": rank_mean(5), "eighth_distance_mean": rank_mean(8),
        "same_grid_phase_count_mean": float(np.mean(same_counts)),
        "same_grid_phase_count_min": int(np.min(same_counts)), "same_grid_phase_count_max": int(np.max(same_counts)),
        "opposite_grid_phase_count_mean": float(np.mean(opposite_counts)),
        "n_queries_same_phase_below_k": int(np.sum(np.asarray(same_counts) < k)),
        "kth_neighbor_opposite_grid_fraction": float(np.mean(kth_offsets == 32)),
        "kth_neighbor_same_grid_fraction": float(np.mean(kth_offsets == 0)),
        "kth_neighbor_self_fraction": kth_self / len(queries), "kth_neighbor_overlap_fraction": kth_overlap / len(queries),
        "original_tail_recall": original_tail["value"], "event_internal_tail_recall": internal_tail["value"],
        "forward_point_tail_recall": metrics["forward_point_tail"]["value"],
        "original_head_recall": metrics["window_overlap_head"]["value"],
        "event_internal_head_recall": metrics["event_internal_head"]["value"],
        "forward_point_head_recall": metrics["forward_point_head"]["value"],
        "n_original_tail": original_tail["n_evaluable"], "n_original_tail_post_event": original_tail["n_score_post_event"],
        "n_event_internal_tail": internal_tail["n_evaluable"], "n_forward_tail_points": metrics["forward_point_tail"]["n_evaluable"],
        "normal_window_fpr": float(np.mean(scores[normal_windows] > threshold)) if len(normal_windows) else np.nan,
        "normal_forward_point_fpr": float(np.mean(mapped[normal_points] > threshold)) if len(normal_points) else np.nan,
        "n_normal_windows": len(normal_windows), "n_normal_forward_points": len(normal_points),
        "anomaly_score_internal_tail_mean": float(np.mean(scores[internal_ids])),
        "tail_margin_mean": float(np.mean(margin)), "tail_margin_median": float(np.median(margin)),
        "tail_margin_min": float(np.min(margin)), "tail_margin_q05": float(np.quantile(margin, .05)),
        "original_tail_contamination_pre": float(np.mean(qpre[original_tail_ids])),
        "internal_tail_contamination_pre": float(np.mean(qpre[internal_ids])),
        "original_contamination_post": float(np.mean(qpost[overlap])),
        "trajectory_sha256": hashlib.sha256(np.nan_to_num(scores, nan=-999).tobytes()).hexdigest(),
    }
    RESULTS.append(result)


def original_controls() -> None:
    source = WORKSPACE / "adaptation-retention" / "exp2_adaptation_retention" / "results"
    for seed in SEEDS:
        file = f"step_L1024_s{seed:03d}"
        with np.load(DATA / "synthetic" / "v6" / f"{file}.npz", allow_pickle=False) as s:
            values, labels = s["values"], s["b_label"]
        rep, starts = raw_representations(values, 32)
        trajectories = {k: rolling(rep, list(range(8, 16)), 16, labels, starts, k) for k in KS}
        with np.load(source / "trajectories" / f"{file}_threshold_only.npz", allow_pickle=False) as old:
            max_score_error = float(np.nanmax(np.abs(old["scores"] - trajectories[5][0])))
            for arm, r in (("T16", 16), ("T8", 8)):
                row = next(x for x in RESULTS if x["experiment_family"] == "fixed_original_k_reference"
                           and x["seed"] == seed and x["k"] == 5 and x["reference_size"] == r) if any(
                    x["seed"] == seed and x["k"] == 5 and x["reference_size"] == r for x in RESULTS) else None
                ORIGINAL_CHECKS.append({"seed": seed, "arm": arm, "max_score_error": max_score_error,
                                        "reported_threshold": float(old["threshold16" if r == 16 else "threshold8"]),
                                        "reported_tail_recall": float(np.mean(old["scores"][old["tail_ids"]] > old["threshold16" if r == 16 else "threshold8"]))})
        for k in KS:
            scores, qpre, qpost = trajectories[k]
            for r in (8, 16):
                evaluate_configuration(family="fixed_original_k_reference", background="original_periodic", seed=seed,
                                       stride=32, k=k, reference_size=r, scheme="original",
                                       refs=np.arange(16 - r, 16), queries=np.arange(16), rep=rep, starts=starts,
                                       labels=labels, scores=scores, qpre=qpre, qpost=qpost, fixed_original=True)
        for r in (8, 16):
            scores, qpre, qpost = trajectories[5]
            evaluate_configuration(family="fixed_original_self_exclusion", background="original_periodic", seed=seed,
                                   stride=32, k=5, reference_size=r, scheme="self_excluded",
                                   refs=np.arange(16 - r, 16), queries=np.arange(16), rep=rep, starts=starts,
                                   labels=labels, scores=scores, qpre=qpre, qpost=qpost, fixed_original=True)
        new = [x for x in RESULTS if x["experiment_family"] == "fixed_original_k_reference" and x["seed"] == seed and x["k"] == 5]
        for check in ORIGINAL_CHECKS[-2:]:
            r = 16 if check["arm"] == "T16" else 8
            row = next(x for x in new if x["reference_size"] == r)
            check.update({"recomputed_threshold": row["threshold"], "recomputed_tail_recall": row["original_tail_recall"],
                          "strict_tail_recall": row["event_internal_tail_recall"]})
        print(f"original calibration seed {seed}; max k5 trajectory error {max_score_error:.3g}", flush=True)


def prospective_controls() -> None:
    backgrounds = ("original_periodic", "mixed_periodic", "nonperiodic_ar1")
    configs: dict[tuple, list[str]] = {}
    def add(background: str, stride: int, k: int, r: int, family: str) -> None:
        configs.setdefault((background, stride, k, r), []).append(family)
    for background in backgrounds:
        for r in (8, 16, 32):
            add(background, 32, 5, r, "strict_reference_size")
        for stride in (16, 24, 32, 64):
            add(background, stride, 5, 8, "strict_stride")
    for k in KS:
        for r in (8, 16):
            add("original_periodic", 32, k, r, "strict_k_reference_interaction")
    for seed in SEEDS:
        signals = {background: make_background(background, seed) for background in backgrounds}
        with np.load(DATA / "synthetic" / "v6" / f"step_L1024_s{seed:03d}.npz", allow_pickle=False) as old:
            assert np.array_equal(signals["original_periodic"][0][:1024], old["values"][:1024])
        trajectory_cache: dict[tuple, tuple] = {}
        for (background, stride, k, r), families in sorted(configs.items()):
            values, labels = signals[background]
            rep_key = (background, stride)
            if rep_key not in trajectory_cache:
                trajectory_cache[rep_key] = raw_representations(values, stride)
            rep, starts = trajectory_cache[rep_key]
            score_key = (background, stride, k)
            if score_key not in trajectory_cache:
                trajectory_cache[score_key] = rolling(rep, list(range(72, 80)), 80, labels, starts, k)
            scores, qpre, qpost = trajectory_cache[score_key]
            family = "+".join(sorted(set(families)))
            evaluate_configuration(family=family, background=background, seed=seed, stride=stride, k=k,
                                   reference_size=r, scheme="original", refs=np.arange(r), queries=np.arange(64, 80),
                                   rep=rep, starts=starts, labels=labels, scores=scores, qpre=qpre, qpost=qpost,
                                   fixed_original=False)
        print(f"prospective calibration seed {seed}: {len(configs)} unique configurations", flush=True)
    print(f"prospective unique design cells: {len(configs)}", flush=True)


def main() -> None:
    started = time.time()
    original_controls()
    prospective_controls()
    results = pd.DataFrame(RESULTS)
    results.to_csv(OUT / "CALIBRATION_EXPERIMENT_RESULTS.csv", index=False)
    pd.DataFrame(DISTANCES).to_csv(OUT / "NEIGHBOR_DISTANCE_AUDIT.csv", index=False)
    checks = pd.DataFrame(ORIGINAL_CHECKS)
    checks["threshold_difference"] = checks.recomputed_threshold - checks.reported_threshold
    checks["tail_recall_difference"] = checks.recomputed_tail_recall - checks.reported_tail_recall
    checks.to_csv(OUT / "CALIBRATION_ORIGINAL_REPRODUCTION_CHECK.csv", index=False)
    summary = results.groupby(["experiment_family", "background", "stride", "k", "reference_size", "calibration_scheme"], dropna=False).agg(
        n_seeds=("seed", "size"), threshold_mean=("threshold", "mean"),
        calibration_distance_mean=("calibration_distance_mean", "mean"),
        kth_opposite_fraction=("kth_neighbor_opposite_grid_fraction", "mean"),
        original_tail_mean=("original_tail_recall", "mean"), internal_tail_mean=("event_internal_tail_recall", "mean"),
        forward_tail_mean=("forward_point_tail_recall", "mean"), normal_window_fpr=("normal_window_fpr", "mean"),
        normal_forward_fpr=("normal_forward_point_fpr", "mean"), margin_mean=("tail_margin_mean", "mean")).reset_index()
    summary.to_csv(OUT / "CALIBRATION_EXPERIMENT_SUMMARY.csv", index=False)
    print(f"saved {len(results)} runs, {len(DISTANCES)} distance rows; elapsed {time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
