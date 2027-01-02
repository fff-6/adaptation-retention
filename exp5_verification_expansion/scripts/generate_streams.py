"""Generate the frozen 540-stream factorial suite and query schedules."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1]
DATA = OUT / "data"
DURATIONS = (512, 1024, 2048)
STRENGTHS = {"weak": 0, "medium": 1, "strong": 2}
BACKGROUNDS = ("none", "post_event_normal_drift")
SHAPES = ("mean_shift", "variance_scale", "frequency_shift")
GAMMAS = {
    "mean_shift": {"weak": 0.75, "medium": 1.50, "strong": 3.00},
    "variance_scale": {"weak": 1.25, "medium": 1.75, "strong": 2.50},
    "frequency_shift": {"weak": 1.05, "medium": 1.15, "strong": 1.30},
}
PILOT_IDS = []


def generate(stream_id: str, duration: int, strength: str, background: str,
             shape: str, seed_index: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = 2560 + duration + 2048
    t = np.arange(n)
    phi1, phi2 = rng.uniform(0, 2 * np.pi, size=2)
    noise = 0.05 * rng.normal(size=n)
    base = np.sin(2 * np.pi * t / 64 + phi1) + 0.35 * np.sin(2 * np.pi * t / 96 + phi2)
    x = base + noise
    sigma0 = float(np.std(x[:1024])) + 1e-8
    a, b = 2560, 2560 + duration
    gamma = GAMMAS[shape][strength]
    if shape == "mean_shift":
        x[a:b] += gamma * sigma0
    elif shape == "variance_scale":
        center = float(np.mean(x[:1024]))
        x[a:b] = center + gamma * (x[a:b] - center)
    elif shape == "frequency_shift":
        x[a:b] = (np.sin(2 * np.pi * gamma * t[a:b] / 64 + phi1)
                  + 0.35 * np.sin(2 * np.pi * gamma * t[a:b] / 96 + phi2) + noise[a:b])
    else:
        raise ValueError(shape)
    labels = np.zeros(n, dtype=np.uint8)
    labels[a:b] = 1
    drift_active = np.zeros(n, dtype=np.uint8)
    drift_start = b + 512
    if background == "post_event_normal_drift":
        post = t[drift_start:]
        u = np.clip((post - drift_start) / 256, 0, 1)
        ratio = 64 / 48
        freq1 = (1 - u) / 64 + u * ratio / 64
        freq2 = (1 - u) / 96 + u * ratio / 96
        phase1 = 2 * np.pi * t[drift_start] / 64 + phi1 + 2 * np.pi * np.r_[0, np.cumsum(freq1[1:])]
        phase2 = 2 * np.pi * t[drift_start] / 96 + phi2 + 2 * np.pi * np.r_[0, np.cumsum(freq2[1:])]
        x[drift_start:] = np.sin(phase1) + 0.35 * np.sin(phase2) + noise[drift_start:] + 1.5 * sigma0 * u
        drift_active[drift_start:] = 1
    elif background != "none":
        raise ValueError(background)
    return dict(values=x, anomaly_label=labels, drift_active=drift_active,
                stream_id=stream_id, duration=duration, strength=strength,
                background=background, anomaly_shape=shape, gamma=gamma,
                seed_index=seed_index, seed=seed, event_start=a, event_end_exclusive=b,
                baseline_sigma=sigma0, drift_start=drift_start if background != "none" else -1,
                drift_transition_length=256 if background != "none" else 0,
                phase1=phi1, phase2=phi2)


def main() -> None:
    stream_dir = DATA / "streams"
    stream_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    cell = 0
    for duration in DURATIONS:
        for strength in STRENGTHS:
            for background in BACKGROUNDS:
                for shape in SHAPES:
                    for seed_index in range(10):
                        seed = 20270000 + cell * 100 + seed_index
                        stream_id = f"L{duration}_{strength}_{background}_{shape}_r{seed_index:02d}"
                        d = generate(stream_id, duration, strength, background, shape, seed_index, seed)
                        np.savez_compressed(stream_dir / f"{stream_id}.npz", **d)
                        rows.append({k: v for k, v in d.items() if k not in {"values", "anomaly_label", "drift_active"}})
                        if duration == 512 and strength == "medium" and background == "none" and seed_index == 0:
                            PILOT_IDS.append(stream_id)
                        if duration == 2048 and strength == "medium" and background == "post_event_normal_drift" and seed_index == 0:
                            PILOT_IDS.append(stream_id)
                    cell += 1
    params = pd.DataFrame(rows)
    params["robustness_selected"] = params.seed_index < 2
    params.to_csv(DATA / "STREAM_GENERATION_PARAMETERS.csv", index=False)
    schedules = []
    for duration in DURATIONS:
        n_points = 2560 + duration + 2048
        n_windows = (n_points - 512) // 32 + 1
        for budget in (4, 8, 16):
            query_windows = np.arange(8, n_windows)
            query_windows = query_windows[query_windows % budget == 0]
            schedules.append({"duration": duration, "n_points": n_points, "n_windows": n_windows,
                              "B": budget, "scheduled_query_opportunities": len(query_windows),
                              "query_window_ids": ";".join(map(str, query_windows))})
    pd.DataFrame(schedules).to_csv(DATA / "QUERY_SCHEDULES.csv", index=False)
    (DATA / "PILOT_STREAM_IDS.json").write_text(json.dumps(PILOT_IDS, indent=2), encoding="utf-8")
    print(f"generated {len(params)} streams in {stream_dir}; robust={params.robustness_selected.sum()}; pilot={PILOT_IDS}")


if __name__ == "__main__":
    main()
