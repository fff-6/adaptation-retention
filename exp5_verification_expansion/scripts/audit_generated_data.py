"""Audit all generated streams independently of detection outcomes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1]
DATA = EXP / "data"


def dominant_frequency(x: np.ndarray) -> float:
    spectrum = np.abs(np.fft.rfft(x - x.mean()))
    return float(np.argmax(spectrum[1:]) + 1)


def main() -> None:
    from generate_streams import generate
    params = pd.read_csv(DATA / "STREAM_GENERATION_PARAMETERS.csv")
    rows = []
    for item in params.itertuples(index=False):
        path = DATA / "streams" / f"{item.stream_id}.npz"
        with np.load(path, allow_pickle=False) as s:
            x, labels, drift = s["values"], s["anomaly_label"], s["drift_active"]
        regenerated = generate(item.stream_id, item.duration, item.strength, item.background,
                               item.anomaly_shape, item.seed_index, item.seed)
        a, b = item.event_start, item.event_end_exclusive
        pre = x[a - item.duration:a] if a >= item.duration else x[:a]
        event = x[a:b]
        assert len(pre) == len(event)
        rows.append({
            "stream_id": item.stream_id, "duration": item.duration, "strength": item.strength,
            "background": item.background, "anomaly_shape": item.anomaly_shape,
            "seed": item.seed, "n_points": len(x), "event_start": a, "event_end_exclusive": b,
            "label_positive_points": int(labels.sum()),
            "labels_match_event": bool(np.array_equal(labels, ((np.arange(len(x)) >= a) & (np.arange(len(x)) < b)).astype(np.uint8))),
            "drift_labels_all_normal": bool((labels[drift > 0] == 0).all()),
            "values_finite": bool(np.isfinite(x).all()),
            "exact_regenerated_values": bool(np.array_equal(x, regenerated["values"])),
            "exact_regenerated_labels": bool(np.array_equal(labels, regenerated["anomaly_label"])),
            "mean_shift_sigma": float((event.mean() - pre.mean()) / item.baseline_sigma),
            "std_ratio": float(event.std() / (pre.std() + 1e-12)),
            "dominant_frequency_event_over_pre": dominant_frequency(event) / dominant_frequency(pre),
            "strict_internal_windows": item.duration // 32,
            "strict_internal_tail_windows": item.duration // 64,
            "drift_start": item.drift_start,
        })
    audit = pd.DataFrame(rows)
    assert audit.exact_regenerated_values.all() and audit.exact_regenerated_labels.all()
    assert audit.labels_match_event.all() and audit.drift_labels_all_normal.all() and audit.values_finite.all()
    assert (audit.label_positive_points == audit.duration).all()
    audit.to_csv(DATA / "DATA_GENERATION_AUDIT.csv", index=False)
    print(audit.groupby("anomaly_shape")[["mean_shift_sigma", "std_ratio", "dominant_frequency_event_over_pre"]].agg(["mean", "min", "max"]).to_string())
    print(f"validated {len(audit)} streams; strict internal windows by duration: {audit.groupby('duration').strict_internal_windows.unique().to_dict()}")


if __name__ == "__main__":
    main()
