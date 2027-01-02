"""Core detector, matched-query replay, and frozen evaluation utilities."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parent
sys.path.insert(0, str(REPO / "exp4_temporal_retention_calibration" / "scripts"))
sys.path.insert(0, str(REPO / "third_party" / "TSB-AD"))
from strict_metrics import (evaluate_shared_event, forward_scores, internal_partitions,
                            original_partitions, overlap_ids)
from TSB_AD.evaluation.basic_metrics import basic_metricor

W, STRIDE = 512, 32
ARMS = ("A_no_verification", "B_verification_no_propagation", "C_matched_query_propagation")


def raw_representation(values: np.ndarray, starts: np.ndarray) -> np.ndarray:
    windows = values[starts[:, None] + np.arange(W)[None, :]]
    return (windows - windows.mean(axis=1, keepdims=True)) / (windows.std(axis=1, keepdims=True) + 1e-8)


def stat_features(win: np.ndarray) -> np.ndarray:
    w = win - win.mean()
    sd = w.std() + 1e-12
    qs = np.quantile(w, [0.05, 0.25, 0.5, 0.75, 0.95])
    spec = np.abs(np.fft.rfft(w))
    n_spec = len(spec)
    ac = [float(np.corrcoef(w[:-k], w[k:])[0, 1]) for k in (1, 2, 3)]
    ac = [0.0 if not np.isfinite(a) else a for a in ac]
    base = np.array([w.mean(), sd, w.min(), w.max(),
                     float(np.polyfit(np.arange(len(w)), w, 1)[0]),
                     float(np.mean(np.abs(np.diff(np.sign(w)))) / 2),
                     float(np.argmax(spec) / n_spec),
                     float(spec[:n_spec // 4].sum() / (spec.sum() + 1e-12)),
                     float(np.mean(w ** 3) / sd ** 3),
                     float(np.mean(w ** 4) / sd ** 4 - 3)])
    return np.concatenate([base, qs, ac])


def stats_representation(values: np.ndarray, starts: np.ndarray) -> np.ndarray:
    windows = values[starts[:, None] + np.arange(W)[None, :]]
    features = np.stack([stat_features(x) for x in windows])
    mu, sd = features[:8].mean(axis=0), features[:8].std(axis=0)
    return (features - mu) / (sd + 1e-12)


def score_details(q: np.ndarray, memory: np.ndarray, memory_labels: np.ndarray, k: int):
    if len(memory) == 0:
        return 0.0, np.nan, 0, 0
    qn = q / (np.linalg.norm(q) + 1e-12)
    mn = memory / (np.linalg.norm(memory, axis=1, keepdims=True) + 1e-12)
    d = 1.0 - qn @ mn.T
    order = np.argsort(d, kind="stable")
    kk = min(k, len(memory))
    selected = order[:kk]
    return (float(d[order[kk - 1]]), float(d[order[0]]),
            int((~memory_labels[selected]).sum()), int(memory_labels[selected].sum()))


def calibrate(rep: np.ndarray, scheme: str, k: int) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    if scheme == "original_prefix8":
        refs = np.arange(8)
        queries = np.arange(8)
        scores = np.array([score_details(rep[t], rep[refs], np.zeros(len(refs), bool), k)[0] for t in queries])
        positive = scores[scores > 0]
        threshold = float(np.quantile(positive, .95)) if len(positive) else float(np.quantile(scores, .95))
    elif scheme in {"separated_R16", "separated_R32"}:
        size = int(scheme[-2:])
        refs = np.arange(size)
        queries = np.arange(32, 48) if size == 16 else np.arange(48, 64)
        assert refs[-1] * STRIDE + W - 1 < queries[0] * STRIDE
        assert queries[-1] * STRIDE + W <= 2560
        scores = np.array([score_details(rep[t], rep[refs], np.zeros(len(refs), bool), k)[0] for t in queries])
        threshold = float(np.quantile(scores, .95))
    else:
        raise ValueError(scheme)
    beta = 2.0 * float(np.median(scores))
    return threshold, beta, scores, refs, queries


def simulate(rep: np.ndarray, starts: np.ndarray, labels: np.ndarray, budget: int, arm: str,
             beta: float, threshold: float, *, capacity: int = 32, k: int = 5,
             tau: float = .9, horizon: int = 16):
    if arm not in ARMS:
        raise ValueError(arm)
    n = len(rep)
    wlabels = np.array([labels[s:s + W].any() for s in starts], dtype=bool)
    mem = list(range(8))
    staged: list[tuple[int, bool]] = []
    refs: list[tuple[int, np.ndarray]] = []
    windows = []
    decisions = []
    counters = dict(scheduled_flush_times=0, scheduled_query_opportunities=0, actual_queries=0,
                    skipped_opportunities=0, buffer_flushes=0, total_candidates=0,
                    normal_writes=0, anomalous_writes=0, gate_rejected_candidates=0,
                    normal_gate_rejections=0, anomalous_gate_rejections=0,
                    propagation_matched_windows=0, blocked_anomalous_candidates=0,
                    blocked_normal_candidates=0)
    query_ids, flush_sizes = [], []
    propagation = arm == "C_matched_query_propagation"
    verification = arm != "A_no_verification"

    def add_write(j: int) -> None:
        mem.append(j)
        if len(mem) > capacity:
            del mem[0]
        if wlabels[j]:
            counters["anomalous_writes"] += 1
        else:
            counters["normal_writes"] += 1

    for t in range(8, n):
        counters["total_candidates"] += 1
        mem_lab = wlabels[mem]
        score, nearest, normal_nn, anom_nn = score_details(rep[t], rep[mem], mem_lab, k)
        pre_contam = float(mem_lab.mean())
        pre_span = int((max(mem) - min(mem)) * STRIDE + W)
        z = rep[t] / (np.linalg.norm(rep[t]) + 1e-12)
        hit = propagation and any(1 <= t - tv <= horizon and float(np.dot(z, zv)) > tau for tv, zv in refs)
        if hit:
            counters["propagation_matched_windows"] += 1
        staged.append((t, hit))
        query_candidate, query_answer = -1, ""
        if t % budget == 0:
            counters["scheduled_flush_times"] += 1
            counters["buffer_flushes"] += 1
            flush_sizes.append(len(staged))
            if verification:
                counters["scheduled_query_opportunities"] += 1
            if not staged:
                if verification:
                    counters["skipped_opportunities"] += 1
            else:
                if verification:
                    cand = staged[-1][0]
                    ans_anom = bool(wlabels[cand])
                    query_candidate = cand
                    query_answer = "anomaly" if ans_anom else "normal"
                    counters["actual_queries"] += 1
                    query_ids.append(cand)
                    if ans_anom:
                        if propagation:
                            refs.append((t, rep[cand] / (np.linalg.norm(rep[cand]) + 1e-12)))
                        decisions.append(dict(window=t, candidate=cand, decision="verified_anomaly_reject",
                                              candidate_anomalous=1, rescore=np.nan, propagation_match=int(dict(staged)[cand])))
                    else:
                        add_write(cand)
                        decisions.append(dict(window=t, candidate=cand, decision="verified_normal_write",
                                              candidate_anomalous=0, rescore=np.nan, propagation_match=int(dict(staged)[cand])))
                for j, was_hit in staged:
                    if verification and j == query_candidate:
                        continue
                    if propagation and was_hit:
                        counters["blocked_anomalous_candidates" if wlabels[j] else "blocked_normal_candidates"] += 1
                        decisions.append(dict(window=t, candidate=j, decision="propagation_block",
                                              candidate_anomalous=int(wlabels[j]), rescore=np.nan, propagation_match=1))
                        continue
                    a_j = score_details(rep[j], rep[mem], wlabels[mem], k)[0]
                    if a_j <= beta:
                        add_write(j)
                        decision = "gate_write"
                    else:
                        counters["gate_rejected_candidates"] += 1
                        counters["anomalous_gate_rejections" if wlabels[j] else "normal_gate_rejections"] += 1
                        decision = "gate_reject"
                    decisions.append(dict(window=t, candidate=j, decision=decision,
                                          candidate_anomalous=int(wlabels[j]), rescore=a_j,
                                          propagation_match=int(was_hit)))
                staged = []
        post_contam = float(wlabels[mem].mean())
        windows.append(dict(window=t, start=int(starts[t]), end_inclusive=int(starts[t] + W - 1),
                            score_available_at=int(starts[t] + W), raw_score=score,
                            threshold=threshold, margin=score - threshold, alarm=int(score > threshold),
                            nearest_neighbor_distance=nearest, normal_neighbor_count=normal_nn,
                            anomalous_neighbor_count=anom_nn, pre_update_contamination=pre_contam,
                            post_update_contamination=post_contam,
                            pre_update_anomalous_entries=int(mem_lab.sum()), memory_occupancy=len(mem),
                            memory_oldest_window=min(mem), memory_newest_window=max(mem),
                            memory_span_points=pre_span, propagation_match_at_arrival=int(hit),
                            active_anomaly_references=sum(1 <= t - tv <= horizon for tv, _ in refs),
                            query_candidate=query_candidate, query_answer=query_answer,
                            pending_candidates=len(staged), candidate_anomalous=int(wlabels[t])))
    window_df = pd.DataFrame(windows)
    decision_columns = ["window", "candidate", "decision", "candidate_anomalous", "rescore", "propagation_match"]
    decision_df = pd.DataFrame(decisions, columns=decision_columns)
    normal_candidates = int((~wlabels[8:]).sum())
    anomalous_candidates = int(wlabels[8:].sum())
    pending_normal = int(sum(not wlabels[j] for j, _ in staged))
    pending_anomalous = int(sum(wlabels[j] for j, _ in staged))
    total_writes = counters["normal_writes"] + counters["anomalous_writes"]
    audit = {
        "scheduled_flush_times": counters["scheduled_flush_times"],
        "scheduled_query_opportunities": counters["scheduled_query_opportunities"],
        "actual_queries": counters["actual_queries"],
        "effective_query_rate": counters["actual_queries"] / max(counters["total_candidates"], 1),
        "skipped_opportunities": counters["skipped_opportunities"],
        "buffer_flushes": counters["buffer_flushes"],
        "mean_flush_size": float(np.mean(flush_sizes)) if flush_sizes else 0.0,
        "candidate_windows": counters["total_candidates"], "normal_candidates": normal_candidates,
        "anomalous_candidates": anomalous_candidates, "total_writes": total_writes,
        "normal_writes": counters["normal_writes"], "anomalous_writes": counters["anomalous_writes"],
        "erroneous_write_rate": counters["anomalous_writes"] / total_writes if total_writes else np.nan,
        "gate_rejected_candidates": counters["gate_rejected_candidates"],
        "normal_gate_rejections": counters["normal_gate_rejections"],
        "anomalous_gate_rejections": counters["anomalous_gate_rejections"],
        "propagation_matched_windows": counters["propagation_matched_windows"],
        "blocked_anomalous_candidates": counters["blocked_anomalous_candidates"],
        "blocked_normal_candidates": counters["blocked_normal_candidates"],
        "pending_candidates_at_end": len(staged), "pending_normal_candidates": pending_normal,
        "pending_anomalous_candidates": pending_anomalous,
        "normal_candidate_rejection_rate": 1 - counters["normal_writes"] / normal_candidates if normal_candidates else np.nan,
        "memory_occupancy_final": len(mem),
        "memory_contamination_time_mean": float(window_df.post_update_contamination.mean()),
        "pre_update_contamination_time_mean": float(window_df.pre_update_contamination.mean()),
        "memory_span_time_mean": float(window_df.memory_span_points.mean()),
        "threshold": threshold, "beta_raw": beta,
        "query_candidate_indices": ";".join(map(str, query_ids)),
    }
    return window_df, decision_df, audit


def retrospective_scores(scores: np.ndarray, starts: np.ndarray, n_points: int, valid: np.ndarray) -> np.ndarray:
    total = np.zeros(n_points)
    count = np.zeros(n_points, dtype=int)
    for s, value, ok in zip(starts, scores, valid):
        if ok:
            total[s:s + W] += value
            count[s:s + W] += 1
    out = np.full(n_points, np.nan)
    mask = count > 0
    out[mask] = total[mask] / count[mask]
    return out


def fast_vus(labels: np.ndarray, score: np.ndarray, sliding_window: int = 64, n_thresholds: int = 250) -> float:
    y = np.asarray(labels, int)
    score = np.asarray(score, float)
    if len(y) < 2 or not y.any() or y.all():
        return float("nan")
    if not np.all(np.isfinite(score)):
        raise ValueError("nonfinite VUS input")
    metric = basic_metricor()
    seq = metric.range_convers_new(y)
    order = np.argsort(score, kind="stable")[::-1]
    ss = score[order]
    thresholds = ss[np.linspace(0, len(score) - 1, n_thresholds).astype(int)]
    count = np.searchsorted(-ss, -thresholds, side="right")
    orig_tp = np.r_[0, np.cumsum(y[order], dtype=float)][count]
    positives = float(y.sum())
    aps = []
    for w in range(int(sliding_window) + 1):
        ext = metric.sequencing(y, seq, w)
        tp = np.r_[0, np.cumsum(ext[order], dtype=float)][count]
        pnew = positives + (tp - orig_tp) / 2
        segments = metric.new_sequence(ext, seq, w)
        maxima = np.array([score[a:b + 1].max() for a, b in segments])
        exist = np.mean(maxima[:, None] >= thresholds[None, :], axis=0)
        recall = np.minimum(tp / pnew, 1) * exist
        precision = tp / count
        aps.append(float(np.dot(np.diff(np.r_[0, recall]), precision)))
    return float(np.mean(aps))


def evaluate(window_df: pd.DataFrame, decision_df: pd.DataFrame, audit: dict,
             starts: np.ndarray, labels: np.ndarray, drift_active: np.ndarray) -> dict:
    n = len(starts)
    def full(values) -> np.ndarray:
        out = np.full(n, np.nan, dtype=float)
        out[8:] = np.asarray(values, dtype=float)
        return out
    scores = full(window_df.raw_score)
    nearest = full(window_df.nearest_neighbor_distance)
    normal_nn = full(window_df.normal_neighbor_count)
    anom_nn = full(window_df.anomalous_neighbor_count)
    pre_contam = full(window_df.pre_update_contamination)
    post_contam = full(window_df.post_update_contamination)
    memory_span = full(window_df.memory_span_points)
    threshold = float(audit["threshold"])
    valid = np.isfinite(scores)
    a = int(np.flatnonzero(labels)[0])
    b = int(np.flatnonzero(labels)[-1]) + 1
    rows, eligibility = evaluate_shared_event(starts, labels, a, b, {"arm": scores},
                                              {"arm": threshold}, valid, W)
    metrics = {r["metric"]: r["value"] for r in rows}
    availability = starts + W
    mapped, source = forward_scores(scores, availability, len(labels), valid)
    retro = retrospective_scores(scores, starts, len(labels), valid)
    eval_start = int(availability[8])
    vus_forward = fast_vus(labels[eval_start:], mapped[eval_start:])
    vus_retro = fast_vus(labels[eval_start:], retro[eval_start:])
    event_points = np.arange(a, b)
    hits = event_points[mapped[a:b] > threshold]
    anyhit = np.array([labels[s:s + W].any() for s in starts])
    normal_windows = np.flatnonzero(valid & ~anyhit)
    normal_points = np.flatnonzero((np.arange(len(labels)) >= eval_start) & (labels == 0) & (source >= 0))
    overlap = overlap_ids(starts, W, a, b, valid)
    head, tail = original_partitions(overlap)
    internal, ihead, itail = internal_partitions(starts, W, a, b, valid)
    drift_start = int(np.flatnonzero(drift_active)[0]) if drift_active.any() else -1
    post_start = drift_start + 256 if drift_start >= 0 else len(labels) + 1
    post_windows = np.flatnonzero(valid & (starts >= post_start) & ~anyhit)
    post_points = np.flatnonzero((np.arange(len(labels)) >= post_start) & (labels == 0) & (source >= 0))
    result = {
        **metrics, "vus_pr_forward": vus_forward, "vus_pr_retro_offline": vus_retro,
        "event_recall": float(bool(len(hits))), "detection_delay": int(hits[0] - a) if len(hits) else np.nan,
        "normal_window_fpr": float(np.mean(scores[normal_windows] > threshold)),
        "normal_forward_point_fpr": float(np.mean(mapped[normal_points] > threshold)),
        "post_shift_window_fpr": float(np.mean(scores[post_windows] > threshold)) if len(post_windows) else np.nan,
        "post_shift_forward_point_fpr": float(np.mean(mapped[post_points] > threshold)) if len(post_points) else np.nan,
        "window_overlap_score_ratio": float(np.mean(scores[tail]) / (np.mean(scores[head]) + 1e-12)),
        "event_internal_score_ratio": float(np.mean(scores[itail]) / (np.mean(scores[ihead]) + 1e-12)),
        "margin_internal_tail_mean": float(np.mean(scores[itail] - threshold)),
        "margin_internal_tail_median": float(np.median(scores[itail] - threshold)),
        "margin_internal_tail_q05": float(np.quantile(scores[itail] - threshold, .05)),
        "nearest_distance_internal_tail_mean": float(nearest[itail].mean()),
        "normal_neighbors_internal_tail_mean": float(normal_nn[itail].mean()),
        "anomalous_neighbors_internal_tail_mean": float(anom_nn[itail].mean()),
        "internal_tail_contamination_pre": float(pre_contam[itail].mean()),
        "internal_tail_contamination_post": float(post_contam[itail].mean()),
        "memory_span_at_last_internal": float(memory_span[internal[-1]]),
        "n_overlap_windows": len(overlap), "n_overlap_tail_windows": len(tail),
        "n_event_internal_windows": len(internal), "n_event_internal_tail_windows": len(itail),
        "n_forward_tail_points": eligibility["n_forward_tail_points"],
        "event_internal_evaluable": bool(len(internal) and len(ihead) and len(itail)),
        "forward_point_coverage": eligibility["forward_point_coverage"],
        "anomalous_writes_prevented_per_query": audit["blocked_anomalous_candidates"] / max(audit["actual_queries"], 1),
        "propagation_influenced_per_query": audit["propagation_matched_windows"] / max(audit["actual_queries"], 1),
        "normal_blocked_per_query": audit["blocked_normal_candidates"] / max(audit["actual_queries"], 1),
    }
    return result
