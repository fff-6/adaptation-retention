"""Frozen, causal retention metrics for the temporal/calibration audit."""
from __future__ import annotations

import numpy as np

METRICS = (
    "window_overlap_head",
    "window_overlap_tail",
    "event_internal_head",
    "event_internal_tail",
    "forward_point_head",
    "forward_point_tail",
)


def contiguous_events(labels: np.ndarray) -> list[tuple[int, int]]:
    """Return maximal positive runs as half-open [a, b) intervals."""
    y = np.asarray(labels) > 0
    d = np.diff(np.concatenate(([0], y.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def overlap_ids(starts: np.ndarray, window: int, a: int, b: int,
                valid: np.ndarray | None = None) -> np.ndarray:
    starts = np.asarray(starts, dtype=int)
    ids = np.flatnonzero((starts < b) & (starts + window > a))
    if valid is not None:
        ids = ids[np.asarray(valid, dtype=bool)[ids]]
    return ids


def original_partitions(ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    half = len(ids) // 2
    return ids[:half], ids[half:]


def internal_partitions(starts: np.ndarray, window: int, a: int, b: int,
                        valid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids = overlap_ids(starts, window, a, b, valid)
    availability = np.asarray(starts, dtype=int)[ids] + window
    ids = ids[(availability >= a) & (availability < b)]
    availability = np.asarray(starts, dtype=int)[ids] + window
    midpoint = (a + b) / 2.0
    return ids, ids[availability < midpoint], ids[availability >= midpoint]


def forward_sources(availability: np.ndarray, n_points: int,
                    valid: np.ndarray | None = None) -> np.ndarray:
    """Latest completed window at each point; -1 means no usable causal score."""
    availability = np.asarray(availability, dtype=int)
    if np.any(np.diff(availability) < 0):
        raise ValueError("availability must be nondecreasing")
    source = np.searchsorted(availability, np.arange(n_points), side="right") - 1
    if valid is not None:
        ok = source >= 0
        source[~ok] = 0
        source[~np.asarray(valid, dtype=bool)[source]] = -1
    return source


def forward_scores(scores: np.ndarray, availability: np.ndarray, n_points: int,
                   valid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    source = forward_sources(availability, n_points, valid)
    out = np.full(n_points, np.nan, dtype=float)
    ok = source >= 0
    out[ok] = np.asarray(scores, dtype=float)[source[ok]]
    return out, source


def point_partitions(a: int, b: int, source: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = np.arange(a, b, dtype=int)
    midpoint = (a + b) / 2.0
    head = points[points < midpoint]
    tail = points[points >= midpoint]
    valid = source[points] >= 0
    return points[valid], head[source[head] >= 0], tail[source[tail] >= 0]


def recall(scores: np.ndarray, ids: np.ndarray, threshold: float) -> dict:
    ids = np.asarray(ids, dtype=int)
    if not len(ids):
        return {"value": np.nan, "n_evaluable": 0, "n_detected": 0, "status": "not_evaluable"}
    selected = np.asarray(scores, dtype=float)[ids]
    if not np.isfinite(selected).all():
        raise ValueError("non-finite score in a shared valid evaluation interval")
    detected = selected > threshold
    return {"value": float(detected.mean()), "n_evaluable": int(len(ids)),
            "n_detected": int(detected.sum()), "status": "evaluable"}


def evaluate_shared_event(starts: np.ndarray, labels: np.ndarray, a: int, b: int,
                          scores: dict[str, np.ndarray], thresholds: dict[str, float],
                          valid: np.ndarray, window: int = 512) -> tuple[list[dict], dict]:
    """Evaluate all policies on identical window/point supports."""
    n_points = len(labels)
    availability = np.asarray(starts, dtype=int) + window
    original = overlap_ids(starts, window, a, b, valid)
    head, tail = original_partitions(original)
    internal, internal_head, internal_tail = internal_partitions(starts, window, a, b, valid)
    source = forward_sources(availability, n_points, valid)
    points, point_head, point_tail = point_partitions(a, b, source)
    partitions = {
        "window_overlap_head": (head, original),
        "window_overlap_tail": (tail, original),
        "event_internal_head": (internal_head, internal),
        "event_internal_tail": (internal_tail, internal),
        "forward_point_head": (point_head, points),
        "forward_point_tail": (point_tail, points),
    }
    eligibility = {
        "event_start": int(a), "event_end_exclusive": int(b), "event_length": int(b - a),
        "event_midpoint": (a + b) / 2.0,
        "n_overlap_windows": int(len(original)),
        "n_overlap_head": int(len(head)), "n_overlap_tail": int(len(tail)),
        "n_overlap_support_crosses_end": int(np.sum((starts[original] < b) & (starts[original] + window > b))),
        "n_overlap_score_post_event": int(np.sum(availability[original] >= b)),
        "n_tail_score_post_event": int(np.sum(availability[tail] >= b)),
        "tail_score_post_event_fraction": float(np.mean(availability[tail] >= b)) if len(tail) else np.nan,
        "n_event_internal_windows": int(len(internal)),
        "n_event_internal_head": int(len(internal_head)), "n_event_internal_tail": int(len(internal_tail)),
        "n_forward_points": int(len(points)), "n_forward_head_points": int(len(point_head)),
        "n_forward_tail_points": int(len(point_tail)),
        "forward_point_coverage": float(len(points) / (b - a)) if b > a else np.nan,
    }
    for name in METRICS:
        selected, _ = partitions[name]
        eligibility[f"{name}_status"] = "evaluable" if len(selected) else "not_evaluable:no_valid_support"
    rows = []
    for policy, trajectory in scores.items():
        mapped, _ = forward_scores(trajectory, availability, n_points, valid)
        for metric, (selected, _) in partitions.items():
            metric_scores = mapped if metric.startswith("forward") else trajectory
            result = recall(metric_scores, selected, thresholds[policy])
            detected_post = 0
            if metric.startswith("window_overlap") and result["n_detected"]:
                detected = selected[trajectory[selected] > thresholds[policy]]
                detected_post = int(np.sum(availability[detected] >= b))
            rows.append({
                "policy": policy, "metric": metric, **result,
                "n_total": int(b - a) if metric.startswith("forward") else int(len(original)),
                "n_score_post_event": int(np.sum(availability[selected] >= b)) if metric.startswith("window_overlap") else 0,
                "n_detected_score_post_event": detected_post,
                "threshold": float(thresholds[policy]),
            })
    return rows, eligibility


def three_recalls(starts: np.ndarray, labels: np.ndarray, a: int, b: int,
                  scores: np.ndarray, threshold: float, valid: np.ndarray,
                  window: int = 512) -> dict[str, float]:
    rows, _ = evaluate_shared_event(starts, labels, a, b, {"policy": scores},
                                    {"policy": threshold}, valid, window)
    return {r["metric"]: r["value"] for r in rows}
