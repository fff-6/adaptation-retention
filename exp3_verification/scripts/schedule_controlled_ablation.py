"""Reconstruct R037 propagation and test a schedule-controlled admission ablation.

All outputs are isolated under exp3_verification/results/verification_audit.
Inputs are the ten existing v4b streams and pooled latent caches. No encoder is run.
"""
from __future__ import annotations

import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("ADRD_REPO", Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get("ADRD_DATA", ROOT / "data"))
sys.path.insert(0, str(ROOT / "legacy"))
import m4_r032_controller as r032  # noqa: E402

SUITE = DATA / "synthetic" / "v4b"
CACHE = DATA / "synthetic" / "v4b_latents"
OUT = Path(__file__).resolve().parent.parent / "results" / "verification_audit"
BUDGETS = (4, 8, 16)
TAU, P = 0.9, 16
CAP, WARMUP, K = r032.MEM_CAP, r032.WARMUP, r032.K


def is_anom(t: int, labels: np.ndarray) -> bool:
    a = t * r032.STRIDE
    b = min(a + r032.WINDOW, len(labels))
    return bool(labels[a:b].any())


def event_tails(starts: np.ndarray, labels: np.ndarray) -> list[int]:
    pts = np.flatnonzero(labels > 0)
    if not len(pts):
        return []
    cuts = np.flatnonzero(np.diff(pts) > r032.STRIDE)
    lo = np.r_[0, cuts + 1]
    hi = np.r_[cuts, len(pts) - 1]
    tails: list[int] = []
    for a, b in zip(lo, hi):
        segment = np.arange(pts[a], pts[b] + 1)
        ids = [i for i, st in enumerate(starts)
               if np.intersect1d(np.arange(st, st + r032.WINDOW), segment).size]
        tails.extend(ids[len(ids) // 2:])
    return tails


def score_window(q: np.ndarray, memory: np.ndarray) -> float:
    """R031 cosine k-NN score (without R032's velocity extrapolation)."""
    if len(memory) < 1:
        return 0.0
    qn = q / (np.linalg.norm(q) + 1e-12)
    mn = memory / (np.linalg.norm(memory, axis=1, keepdims=True) + 1e-12)
    return float(np.sort(1.0 - qn @ mn.T)[min(K, len(memory)) - 1])


def simulate(pooled: np.ndarray, labels: np.ndarray, budget: int, mode: str,
             beta: float, threshold: float) -> tuple[np.ndarray, dict]:
    """Modes: no_propagation, original_short_circuit, schedule_controlled.

    Schedule control preserves every scheduled query/flush and the same newest
    candidate as the no-propagation arm. Propagation only blocks *unqueried*
    matched candidates at flush; queried candidates receive their answer.
    """
    n = len(pooled)
    mem: list[tuple[int, np.ndarray]] = [(i, pooled[i]) for i in range(WARMUP)]
    staged: list[tuple[int, bool]] = []  # candidate id, propagation match at arrival
    refs: list[tuple[int, np.ndarray]] = []
    scores = np.zeros(n, dtype=float)
    scheduled = queried = skipped = flushes = total_candidates = 0
    writes: list[int] = []
    normal_writes = anomalous_writes = rejected = 0
    blocked_anom = blocked_normal = 0
    matched = 0
    memory_contam: list[float] = []
    query_ids: list[int] = []
    flush_sizes: list[int] = []

    def add_write(j: int) -> None:
        nonlocal normal_writes, anomalous_writes
        mem.append((j, pooled[j]))
        if len(mem) > CAP:
            del mem[0]
        writes.append(j)
        if is_anom(j, labels):
            anomalous_writes += 1
        else:
            normal_writes += 1

    for t in range(n):
        if t < WARMUP:
            continue
        scores[t] = score_window(pooled[t], np.asarray([v for _, v in mem]))
        total_candidates += 1
        z = pooled[t] / (np.linalg.norm(pooled[t]) + 1e-12)
        hit = mode != "no_propagation" and any(
            0 <= t - tv <= P and float(np.dot(z, zv)) > TAU for tv, zv in refs
        )
        if hit:
            matched += 1
            if mode == "original_short_circuit":
                skipped += int(t % budget == 0)
                blocked_anom += int(is_anom(t, labels))
                blocked_normal += int(not is_anom(t, labels))
                continue
        staged.append((t, hit))
        if t % budget == 0:
            scheduled += 1
            if not staged:
                skipped += 1
                continue
            cand = staged[-1][0]
            ans_anom = is_anom(cand, labels)
            queried += 1
            query_ids.append(cand)
            flushes += 1
            flush_sizes.append(len(staged))
            if ans_anom:
                if mode != "no_propagation":
                    refs.append((t, pooled[cand] / (np.linalg.norm(pooled[cand]) + 1e-12)))
                rejected += 1
            else:
                add_write(cand)
            for j, was_hit in staged:
                if j == cand:
                    continue
                if mode == "schedule_controlled" and was_hit:
                    if is_anom(j, labels):
                        blocked_anom += 1
                    else:
                        blocked_normal += 1
                    continue
                a_j = score_window(pooled[j], np.asarray([v for _, v in mem]))
                if a_j <= beta:
                    add_write(j)
                else:
                    rejected += 1
            staged = []
        memory_contam.append(float(np.mean([is_anom(i, labels) for i, _ in mem])) if mem else np.nan)

    tail = event_tails(np.arange(n) * r032.STRIDE, labels)
    tail_recall = float(np.mean(scores[tail] > threshold)) if tail else np.nan
    denominator = normal_writes + anomalous_writes
    audit = {
        "mode": mode, "budget_w": budget, "scheduled_query_opportunities": scheduled,
        "actual_queries": queried, "effective_query_rate": queried / max(total_candidates, 1),
        "skipped_opportunities": skipped, "buffer_flushes": flushes,
        "mean_flush_size": float(np.mean(flush_sizes)) if flush_sizes else 0.0,
        "candidate_windows": total_candidates, "total_writes": denominator,
        "normal_writes": normal_writes, "anomalous_writes": anomalous_writes,
        "erroneous_write_rate": anomalous_writes / denominator if denominator else np.nan,
        "rejected_candidates": rejected, "propagation_matched_windows": matched,
        "blocked_anomalous_candidates": blocked_anom, "blocked_normal_candidates": blocked_normal,
        "pending_candidates_at_end": len(staged), "memory_occupancy_final": len(mem),
        "memory_contamination_time_mean": float(np.nanmean(memory_contam)) if memory_contam else np.nan,
        "tail_recall": tail_recall,
        "threshold": threshold,
        "query_candidate_indices": ";".join(map(str, query_ids)),
    }
    return scores, audit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="process first N sorted files (smoke test)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    files = sorted(CACHE.glob("*.npz"))
    if args.limit:
        files = files[:args.limit]
    for cache_file in files:
        stream_file = SUITE / cache_file.name
        with np.load(cache_file, allow_pickle=False) as z, np.load(stream_file, allow_pickle=False) as s:
            pooled = z["lat"].mean(axis=1)
            labels = s["b_label"]
            n = len(pooled)
            calib = np.array([score_window(pooled[t], pooled[:WARMUP]) for t in range(WARMUP)])
            beta = 2.0 * float(np.median(calib))
            pos = calib[calib > 0]
            threshold = float(np.quantile(pos, 0.95)) if len(pos) else float(np.quantile(calib, 0.95))
            for budget in BUDGETS:
                for mode in ("no_propagation", "original_short_circuit", "schedule_controlled"):
                    _, audit = simulate(pooled, labels, budget, mode, beta, threshold)
                    audit.update({"file": cache_file.stem, "duration": int(s["dur"]),
                                  "seed": int(s["seed"]), "n_windows": n,
                                  "warmup_windows": WARMUP, "beta_raw": beta,
                                  "initial_threshold": threshold, "tau": TAU, "horizon": P})
                    rows.append(audit)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "schedule_controlled_ablation.csv", index=False)
    summary = out.groupby(["budget_w", "mode"], dropna=False).agg(
        n_streams=("file", "nunique"), queries_mean=("actual_queries", "mean"),
        query_min=("actual_queries", "min"), query_max=("actual_queries", "max"),
        skipped_mean=("skipped_opportunities", "mean"), flushes_mean=("buffer_flushes", "mean"),
        writes_mean=("total_writes", "mean"), err_write_mean=("erroneous_write_rate", "mean"),
        contamination_mean=("memory_contamination_time_mean", "mean"),
        tail_recall_mean=("tail_recall", "mean"), blocked_anom_mean=("blocked_anomalous_candidates", "mean"),
        blocked_normal_mean=("blocked_normal_candidates", "mean"),
    ).reset_index()
    summary.to_csv(OUT / "schedule_controlled_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
