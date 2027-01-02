"""Standalone trajectory recovery for the historical Table 4 configurations."""
from __future__ import annotations

import numpy as np

W, STRIDE, CAP, WARMUP, K = 512, 32, 32, 8, 5
TAU, HORIZON = 0.9, 16


def score_window(q: np.ndarray, memory: np.ndarray, k: int = K) -> float:
    if len(memory) < 1:
        return 0.0
    qn = q / (np.linalg.norm(q) + 1e-12)
    mn = memory / (np.linalg.norm(memory, axis=1, keepdims=True) + 1e-12)
    return float(np.sort(1.0 - qn @ mn.T)[min(k, len(memory)) - 1])


def is_anom(t: int, labels: np.ndarray) -> bool:
    a = t * STRIDE
    return bool(labels[a:min(a + W, len(labels))].any())


def simulate(pooled: np.ndarray, labels: np.ndarray, budget: int, mode: str,
             beta: float, threshold: float) -> tuple[np.ndarray, dict]:
    if mode not in {"no_propagation", "schedule_controlled"}:
        raise ValueError(mode)
    n = len(pooled)
    mem: list[tuple[int, np.ndarray]] = [(i, pooled[i]) for i in range(WARMUP)]
    staged: list[tuple[int, bool]] = []
    refs: list[tuple[int, np.ndarray]] = []
    scores = np.full(n, np.nan)
    scheduled = queried = skipped = flushes = total_candidates = 0
    writes: list[int] = []
    normal_writes = anomalous_writes = rejected = 0
    blocked_anom = blocked_normal = matched = 0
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

    for t in range(WARMUP, n):
        scores[t] = score_window(pooled[t], np.asarray([v for _, v in mem]))
        total_candidates += 1
        z = pooled[t] / (np.linalg.norm(pooled[t]) + 1e-12)
        hit = mode == "schedule_controlled" and any(
            0 <= t - tv <= HORIZON and float(np.dot(z, zv)) > TAU for tv, zv in refs)
        if hit:
            matched += 1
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
                if mode == "schedule_controlled":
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

    denominator = normal_writes + anomalous_writes
    audit = {
        "mode": mode, "budget_w": budget,
        "scheduled_query_opportunities": scheduled, "actual_queries": queried,
        "effective_query_rate": queried / max(total_candidates, 1),
        "skipped_opportunities": skipped, "buffer_flushes": flushes,
        "mean_flush_size": float(np.mean(flush_sizes)) if flush_sizes else 0.0,
        "candidate_windows": total_candidates, "total_writes": denominator,
        "normal_writes": normal_writes, "anomalous_writes": anomalous_writes,
        "erroneous_write_rate": anomalous_writes / denominator if denominator else np.nan,
        "rejected_candidates": rejected, "propagation_matched_windows": matched,
        "blocked_anomalous_candidates": blocked_anom, "blocked_normal_candidates": blocked_normal,
        "pending_candidates_at_end": len(staged), "memory_occupancy_final": len(mem),
        "memory_contamination_time_mean": float(np.nanmean(memory_contam)) if memory_contam else np.nan,
        "threshold": threshold, "query_candidate_indices": ";".join(map(str, query_ids)),
    }
    return scores, audit
