"""Recompute original and strictly time-consistent retention metrics without encoder inference."""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
OUT = HERE.parents[1]
REPO = HERE.parents[2]
WORKSPACE = HERE.parents[3]
DATA = WORKSPACE / "data"
ARCHIVE = WORKSPACE / "paper_reproducibility" / "research_artifacts_2026-12-30.zip"
sys.path.insert(0, str(HERE.parent))
from strict_metrics import METRICS, contiguous_events, evaluate_shared_event, forward_scores
from verification_replay import K, WARMUP, score_window, simulate

W, STRIDE = 512, 32
ROWS: list[dict] = []
ELIGIBILITY: list[dict] = []


def add_evaluation(base: dict, starts: np.ndarray, labels: np.ndarray, a: int, b: int,
                   scores: dict[str, np.ndarray], thresholds: dict[str, float],
                   valid: np.ndarray, reported: dict | None = None) -> None:
    rows, eligibility = evaluate_shared_event(starts, labels, a, b, scores, thresholds, valid, W)
    for row in rows:
        policy, metric = row["policy"], row["metric"]
        record = {**base, **row}
        if reported and policy in reported:
            key = {"window_overlap_head": "head", "window_overlap_tail": "tail"}.get(metric)
            if key and key in reported[policy]:
                old = float(reported[policy][key])
                record["reported_original_value"] = old
                record["original_reproduction_difference"] = row["value"] - old
        ROWS.append(record)
    ELIGIBILITY.append({**base, **eligibility})


def read_archive_npz(zf: zipfile.ZipFile, stem: str) -> dict[str, np.ndarray]:
    name = f"paper_rewrite/final_validation/trajectories/{stem}_benchmark.npz"
    with zf.open(name) as f:
        with np.load(io.BytesIO(f.read()), allow_pickle=False) as d:
            return {k: d[k].copy() for k in d.files}


def read_archive_meta(zf: zipfile.ZipFile, stem: str) -> dict:
    name = f"paper_rewrite/final_validation/trajectories/{stem}_benchmark.json"
    with zf.open(name) as f:
        return json.load(f)


def faithful_real_scores(stem: str, starts: np.ndarray, initial_ids: list[int]) -> dict[str, np.ndarray]:
    """Figure 2 starts FIFO writes after initialization, unlike the generic benchmark replay."""
    with np.load(DATA / "tsbadu_latents" / f"{stem}.npz", allow_pickle=False) as z:
        pooled = z["lat"].mean(axis=1).astype(np.float64)
    init_ids = np.asarray(initial_ids, dtype=int)
    first_eval = int(init_ids.max()) + 1
    static = np.full(len(pooled), np.nan)
    rolling = np.full(len(pooled), np.nan)
    mem0 = pooled[init_ids]
    mem_roll = list(mem0)
    for t in range(first_eval, len(pooled)):
        static[t] = score_window(pooled[t], mem0)
        rolling[t] = score_window(pooled[t], np.asarray(mem_roll))
        mem_roll.append(pooled[t])
        if len(mem_roll) > 32:
            mem_roll.pop(0)
    return {"static_knn": static, "rolling_knn": rolling}


def real_data() -> None:
    source = REPO / "exp2_adaptation_retention" / "results" / "realdata_tailrecall"
    events = pd.read_csv(source / "realdata_tailrecall_events.csv")
    series = pd.read_csv(source / "realdata_tailrecall_series.csv")
    checks = []
    fpr_rows = []
    replay_cache: dict[str, tuple[dict[str, np.ndarray], str]] = {}
    with zipfile.ZipFile(ARCHIVE) as zf:
        def trajectories(stem: str, d: dict, meta: dict) -> tuple[dict[str, np.ndarray], str]:
            if stem not in replay_cache:
                replay_cache[stem] = (faithful_real_scores(stem, d["starts"], meta["initial_window_ids"]),
                                      "Figure2_post_initialization_float64_replay")
            return replay_cache[stem]
        for stem, group in events.groupby("series", sort=True):
            d = read_archive_npz(zf, stem)
            meta = read_archive_meta(zf, stem)
            starts, labels = d["starts"].astype(int), d["labels"]
            sc, score_source = trajectories(stem, d, meta)
            first_eval = max(meta["initial_window_ids"]) + 1
            valid = (np.arange(len(starts)) >= first_eval) & np.isfinite(sc["static_knn"]) & np.isfinite(sc["rolling_knn"])
            event_lookup = {ab: i for i, ab in enumerate(contiguous_events(labels))}
            for _, event in group.iterrows():
                a = int(event.event_start)
                b = a + int(event.event_len)
                threshold = float(event.threshold)
                selected = bool(event.rolling_head_recall > 0.5)
                base = {
                    "study": "Section 5.1 real persistent events", "source_item": "Figure 2",
                    "cohort": "selected_69" if selected else "candidate_only_92",
                    "original_selected_69": selected, "series": stem, "file": stem,
                    "event_id": event_lookup[(a, b)], "seed": np.nan, "score_source": score_source,
                    "W": W, "stride": int(event.stride), "C": 32, "k": 5,
                    "calibration": "original_prefix", "representation": "MOMENT pooled",
                }
                add_evaluation(base, starts, labels, a, b,
                               {"static": sc["static_knn"], "rolling": sc["rolling_knn"]},
                               {"static": threshold, "rolling": threshold}, valid,
                               {"static": {"head": event.static_head_recall, "tail": event.static_tail_recall},
                                "rolling": {"head": event.rolling_head_recall, "tail": event.rolling_tail_recall}})
                for policy in ("static", "rolling"):
                    original = [r for r in ROWS[-12:] if r["policy"] == policy]
                    for metric in ("window_overlap_head", "window_overlap_tail"):
                        row = next(r for r in original if r["metric"] == metric)
                        checks.append({"series": stem, "event_start": a, "policy": policy, "metric": metric,
                                       "reported": row["reported_original_value"], "recomputed": row["value"],
                                       "difference": row["original_reproduction_difference"]})
        for _, item in series.dropna(subset=["threshold"]).iterrows():
            stem = item["series"]
            d = read_archive_npz(zf, stem)
            meta = read_archive_meta(zf, stem)
            starts, labels = d["starts"].astype(int), d["labels"]
            sc, score_source = trajectories(stem, d, meta)
            first_eval = max(meta["initial_window_ids"]) + 1
            valid = (np.arange(len(starts)) >= first_eval) & np.isfinite(sc["static_knn"]) & np.isfinite(sc["rolling_knn"])
            anyhit = np.array([labels[s:s + W].any() for s in starts])
            normal_windows = np.flatnonzero(valid & ~anyhit)
            availability = starts + W
            begin = int(availability[first_eval]) if first_eval < len(starts) else len(labels)
            for policy, key in (("static", "static_knn"), ("rolling", "rolling_knn")):
                mapped, source_ids = forward_scores(sc[key], availability, len(labels), valid)
                point_ids = np.flatnonzero((np.arange(len(labels)) >= begin) & (labels == 0) & (source_ids >= 0))
                fpr_rows.append({
                    "series": stem, "policy": policy, "threshold": float(item.threshold), "score_source": score_source,
                    "n_normal_windows": len(normal_windows),
                    "window_fpr": float(np.mean(sc[key][normal_windows] > item.threshold)) if len(normal_windows) else np.nan,
                    "n_normal_forward_points": len(point_ids),
                    "forward_point_fpr": float(np.mean(mapped[point_ids] > item.threshold)) if len(point_ids) else np.nan,
                    "reported_window_fpr": float(item[f"fpr_{policy}"]),
                })
    pd.DataFrame(checks).to_csv(OUT / "REALDATA_REPRODUCTION_CHECK.csv", index=False)
    pd.DataFrame(fpr_rows).to_csv(OUT / "REALDATA_FPR_COMPARISON.csv", index=False)
    print(f"real data: {len(events)} candidate events; {len(fpr_rows)} FPR rows; {sum('post_initialization' in s for _, s in replay_cache.values())} faithful short-init replays", flush=True)


def figure4() -> None:
    result_dir = REPO / "exp2_adaptation_retention" / "results"
    with np.load(result_dir / "anomaly_absorption_trajectory.npz", allow_pickle=False) as d:
        starts = d["median_absorption_window_starts"].astype(int)
        labels = d["median_absorption_labels"]
        threshold = float(d["median_absorption_threshold"])
        scores = {p: d[f"median_absorption_{p}_scores"] for p in ("static", "rolling", "beta")}
        contamination = {p: d[f"median_absorption_{p}_contamination_pre"] for p in scores}
    case = pd.read_csv(result_dir / "trajectory_case_selection.csv").iloc[0]
    a, b = int(case.event_start), int(case.event_end_exclusive)
    valid = np.logical_and.reduce([np.isfinite(s) for s in scores.values()])
    base = {"study": "Section 5.4 contamination counterexample", "source_item": "Figure 4",
            "cohort": "median_absorption", "original_selected_69": False,
            "series": str(case.file), "file": str(case.file), "event_id": 0, "seed": int(case.seed),
            "W": W, "stride": STRIDE, "C": 32, "k": 5, "calibration": "original_prefix",
            "representation": "MOMENT pooled"}
    add_evaluation(base, starts, labels, a, b, scores, {p: threshold for p in scores}, valid,
                   {p: {"tail": float(case.rolling_tail_recall)} for p in scores})
    from strict_metrics import internal_partitions, original_partitions, overlap_ids
    ids = overlap_ids(starts, W, a, b, valid)
    head, tail = original_partitions(ids)
    internal, ihead, itail = internal_partitions(starts, W, a, b, valid)
    audit = []
    for t in ids:
        row = {"file": str(case.file), "window_id": int(t), "window_start": int(starts[t]),
               "window_end_inclusive": int(starts[t] + W - 1), "score_available_at": int(starts[t] + W),
               "event_start": a, "event_end_exclusive": b,
               "original_part": "head" if t in head else "tail",
               "event_internal_part": "head" if t in ihead else ("tail" if t in itail else "post_event"),
               "score_post_event": bool(starts[t] + W >= b), "threshold": threshold}
        for p in scores:
            row[f"{p}_score"] = scores[p][t]
            row[f"{p}_alarm"] = bool(scores[p][t] > threshold)
            row[f"{p}_contamination_pre"] = contamination[p][t]
        audit.append(row)
    pd.DataFrame(audit).to_csv(OUT / "FIGURE4_WINDOW_AUDIT.csv", index=False)
    summary = []
    for p in scores:
        summary.append({"policy": p, "last_original_window": int(ids[-1]),
                        "last_original_availability": int(starts[ids[-1]] + W),
                        "contamination_at_last_original": contamination[p][ids[-1]],
                        "last_internal_window": int(internal[-1]),
                        "last_internal_availability": int(starts[internal[-1]] + W),
                        "contamination_at_last_internal": contamination[p][internal[-1]],
                        "mean_contamination_original_tail": float(np.mean(contamination[p][tail])),
                        "mean_contamination_internal_tail": float(np.mean(contamination[p][itail]))})
    pd.DataFrame(summary).to_csv(OUT / "FIGURE4_CONTAMINATION_AUDIT.csv", index=False)
    print("Figure 4: exact window audit complete", flush=True)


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


def table3() -> None:
    historical = pd.read_csv(REPO / "legacy" / "results" / "e02_geometry.csv")
    checks, contamination_rows = [], []
    jobs = [("v4b", 8, ("moment", "raw", "stats")), ("v6", 16, ("raw", "stats"))]
    for suite, warmup, rep_names in jobs:
        files = sorted((DATA / "synthetic" / suite).glob("*.npz"))
        for sf in files:
            with np.load(sf, allow_pickle=False) as s:
                labels = s["b_label"]
                values = s["values"]
                seed = int(s["seed"])
                duration = int(s["dur"])
            starts = np.arange((len(values) - W) // STRIDE + 1) * STRIDE
            idx = starts[:, None] + np.arange(W)[None, :]
            windows = values[idx]
            raw = (windows - windows.mean(axis=1, keepdims=True)) / (windows.std(axis=1, keepdims=True) + 1e-8)
            feats = np.stack([stat_features(x) for x in windows])
            mu, sd = feats[:warmup].mean(axis=0), feats[:warmup].std(axis=0)
            reps = {"raw": raw, "stats": (feats - mu) / (sd + 1e-12)}
            if "moment" in rep_names:
                with np.load(DATA / "synthetic" / f"{suite}_latents" / sf.name, allow_pickle=False) as z:
                    reps["moment"] = z["lat"].mean(axis=1)
            a, b = 1024, 1024 + duration
            anyhit = np.array([labels[s:s + W].any() for s in starts])
            for rep_name in rep_names:
                rep = reps[rep_name]
                mem = list(range(warmup))
                calib = np.array([score_window(rep[t], rep[np.asarray(mem)]) for t in mem])
                threshold = float(np.quantile(calib, 0.95))
                scores = np.full(len(rep), np.nan)
                qpre = np.full(len(rep), np.nan)
                for t in range(warmup, len(rep)):
                    scores[t] = score_window(rep[t], rep[np.asarray(mem)])
                    qpre[t] = float(anyhit[mem].mean())
                    mem = (mem + [t])[-32:]
                valid = np.arange(len(rep)) >= warmup
                base = {"study": "Section 5.5 representation geometry", "source_item": f"Table 3 {suite}",
                        "cohort": suite, "original_selected_69": False, "series": sf.stem, "file": sf.stem,
                        "event_id": 0, "seed": seed, "W": W, "stride": STRIDE, "C": 32, "k": 5,
                        "calibration": f"original_prefix_{warmup}", "representation": rep_name}
                old = historical[(historical.file == sf.stem) & (historical.rep == rep_name)].iloc[0]
                before = len(ROWS)
                add_evaluation(base, starts, labels, a, b, {"rolling": scores}, {"rolling": threshold}, valid,
                               {"rolling": {"tail": float(old.tail_recall)}})
                new = ROWS[before:]
                from strict_metrics import internal_partitions, original_partitions, overlap_ids
                ids = overlap_ids(starts, W, a, b, valid)
                _, tail = original_partitions(ids)
                _, _, itail = internal_partitions(starts, W, a, b, valid)
                tail_distance = float(np.mean(scores[tail]))
                tail_contamination = float(np.mean(qpre[tail]))
                checks.append({"suite": suite, "file": sf.stem, "representation": rep_name,
                               "threshold_reported": old.threshold, "threshold_recomputed": threshold,
                               "tail_recall_reported": old.tail_recall,
                               "tail_recall_recomputed": next(r["value"] for r in new if r["metric"] == "window_overlap_tail"),
                               "distance_reported": old.knn_dist_mean, "distance_recomputed": tail_distance,
                               "contamination_reported": old.contamination, "contamination_recomputed": tail_contamination})
                contamination_rows.append({"suite": suite, "file": sf.stem, "representation": rep_name,
                                           "original_tail_contamination": tail_contamination,
                                           "internal_tail_contamination": float(np.mean(qpre[itail])),
                                           "last_original_contamination": qpre[ids[-1]],
                                           "last_internal_contamination": qpre[internal_partitions(starts, W, a, b, valid)[0][-1]]})
        print(f"Table 3 {suite}: {len(files)} streams", flush=True)
    pd.DataFrame(checks).to_csv(OUT / "TABLE3_REPRODUCTION_CHECK.csv", index=False)
    pd.DataFrame(contamination_rows).to_csv(OUT / "TABLE3_CONTAMINATION_AUDIT.csv", index=False)


def threshold_only() -> None:
    source = REPO / "exp2_adaptation_retention" / "results"
    reported = pd.read_csv(source / "threshold_only_per_seed.csv").set_index("file")
    for f in sorted((source / "trajectories").glob("*_threshold_only.npz")):
        with np.load(f, allow_pickle=False) as d:
            starts, labels, scores = d["starts"].astype(int), d["labels"], d["scores"]
            thresholds = {"rolling_T16": float(d["threshold16"]), "rolling_T8": float(d["threshold8"])}
        file = f.name.replace("_threshold_only.npz", "")
        a, b = contiguous_events(labels)[0]
        valid = np.isfinite(scores)
        old = reported.loc[file]
        for arm in ("rolling_T16", "rolling_T8"):
            recall_key = "tail_recall16" if arm.endswith("16") else "tail_recall8"
            base = {"study": "Section 5.5 fixed-trajectory calibration", "source_item": "threshold-only",
                    "cohort": "v6_L1024_C8", "original_selected_69": False, "series": file, "file": file,
                    "event_id": 0, "seed": int(old.seed), "W": W, "stride": STRIDE, "C": 8, "k": 5,
                    "calibration": arm, "representation": "raw", "fixed_score_trajectory": True}
            add_evaluation(base, starts, labels, a, b, {arm: scores}, {arm: thresholds[arm]}, valid,
                           {arm: {"tail": float(old[recall_key])}})
    print("threshold-only: 20 shared trajectories x 2 thresholds", flush=True)


def adaptation_arms() -> None:
    result_dir = REPO / "exp2_adaptation_retention" / "results"
    scores_df = pd.read_csv(result_dir / "post_drift_window_scores.csv")
    historical = pd.read_csv(result_dir / "adaptation_retention_existing_per_stream.csv")
    fpr_rows = []
    for (file, rep), group in scores_df.groupby(["file", "representation"], sort=True):
        first = group.iloc[0]
        if first.variant != "anom":
            continue
        with np.load(DATA / "synthetic" / "v7" / f"{file}.npz", allow_pickle=False) as s:
            labels = s["anomaly_label"]
        a, b = contiguous_events(labels)[0]
        starts = np.sort(group.window_start.unique()).astype(int)
        scores, thresholds, reported = {}, {}, {}
        for policy in ("static", "rolling"):
            arm = group[group.memory_policy == policy].sort_values("window_index")
            scores[policy] = arm.score.to_numpy(float)
            thresholds[policy] = float(arm.threshold.iloc[0])
            old = historical[(historical.file == file) & (historical.rep == rep) & (historical.policy == policy)].iloc[0]
            reported[policy] = {"tail": float(old.tail_recall)}
        valid = np.ones(len(starts), dtype=bool)
        base = {"study": "Section 5.1 synthetic adaptation-retention", "source_item": "benign-shift anomaly arm",
                "cohort": f"D{int(first.transition_length)}", "original_selected_69": False,
                "series": file, "file": file, "event_id": 0, "seed": int(first.seed),
                "W": W, "stride": STRIDE, "C": 32, "k": 5, "calibration": "original_prefix",
                "representation": rep}
        add_evaluation(base, starts, labels, a, b, scores, thresholds, valid, reported)
    for (file, rep, policy), arm in scores_df.groupby(["file", "representation", "memory_policy"], sort=True):
        with np.load(DATA / "synthetic" / "v7" / f"{file}.npz", allow_pickle=False) as s:
            labels = s["anomaly_label"]
        arm = arm.sort_values("window_index")
        starts = arm.window_start.to_numpy(int)
        scores = arm.score.to_numpy(float)
        valid = np.ones(len(starts), dtype=bool)
        threshold = float(arm.threshold.iloc[0])
        boundary = int(first.transition_length) if False else int(arm.transition_length.iloc[0])
        boundary = 1024 + boundary + 8 * STRIDE
        post = np.flatnonzero(arm.post_drift_normal_window.to_numpy(bool))
        availability = starts + W
        mapped, source = forward_scores(scores, availability, len(labels), valid)
        ids = np.flatnonzero((np.arange(len(labels)) >= boundary) & (labels == 0) & (source >= 0))
        fpr_rows.append({"file": file, "variant": arm.variant.iloc[0], "transition_length": int(arm.transition_length.iloc[0]),
                         "seed": int(arm.seed.iloc[0]), "representation": rep, "policy": policy,
                         "threshold": threshold, "n_normal_windows": len(post),
                         "window_fpr": float(np.mean(scores[post] > threshold)) if len(post) else np.nan,
                         "n_normal_forward_points": len(ids),
                         "forward_point_fpr": float(np.mean(mapped[ids] > threshold)) if len(ids) else np.nan})
    pd.DataFrame(fpr_rows).to_csv(OUT / "SYNTHETIC_FPR_COMPARISON.csv", index=False)
    print("Section 5.1 synthetic arms and FPR comparisons complete", flush=True)


def verification() -> None:
    source = REPO / "exp3_verification" / "results" / "verification_audit"
    historical = pd.read_csv(source / "schedule_controlled_ablation.csv")
    checks = []
    cache_dir = OUT / "cache" / "verification"
    cache_dir.mkdir(parents=True, exist_ok=True)
    for cf in sorted((DATA / "synthetic" / "v4b_latents").glob("*.npz")):
        with np.load(cf, allow_pickle=False) as z, np.load(DATA / "synthetic" / "v4b" / cf.name, allow_pickle=False) as s:
            pooled = z["lat"].mean(axis=1)
            labels = s["b_label"]
            seed, duration = int(s["seed"]), int(s["dur"])
        starts = np.arange(len(pooled)) * STRIDE
        calib = np.array([score_window(pooled[t], pooled[:WARMUP]) for t in range(WARMUP)])
        beta = 2.0 * float(np.median(calib))
        positive = calib[calib > 0]
        threshold = float(np.quantile(positive, 0.95)) if len(positive) else float(np.quantile(calib, 0.95))
        a, b = contiguous_events(labels)[0]
        for budget in (4, 8, 16):
            scores = {}
            for mode in ("no_propagation", "schedule_controlled"):
                trajectory, audit = simulate(pooled, labels, budget, mode, beta, threshold)
                scores[mode] = trajectory
                old = historical[(historical.file == cf.stem) & (historical.budget_w == budget) & (historical["mode"] == mode)].iloc[0]
                for key in ("actual_queries", "total_writes", "normal_writes", "anomalous_writes",
                            "erroneous_write_rate", "memory_contamination_time_mean"):
                    checks.append({"file": cf.stem, "budget": budget, "mode": mode, "field": key,
                                   "reported": old[key], "recomputed": audit[key],
                                   "difference": audit[key] - old[key]})
                np.savez_compressed(cache_dir / f"{cf.stem}_B{budget}_{mode}.npz",
                                    starts=starts, labels=labels, scores=trajectory, threshold=threshold)
                base = {"study": "Section 6.3 historical verification", "source_item": "Table 4",
                        "cohort": f"B{budget}", "original_selected_69": False, "series": cf.stem, "file": cf.stem,
                        "event_id": 0, "seed": seed, "W": W, "stride": STRIDE, "C": 32, "k": 5,
                        "calibration": "original_prefix_positive_q95", "representation": "MOMENT pooled",
                        "duration": duration}
                add_evaluation(base, starts, labels, a, b, {mode: trajectory}, {mode: threshold},
                               np.isfinite(trajectory), {mode: {"tail": float(old.tail_recall)}})
        print(f"Table 4 replay: {cf.stem}", flush=True)
    pd.DataFrame(checks).to_csv(OUT / "VERIFICATION_REPRODUCTION_CHECK.csv", index=False)


def real_inference() -> None:
    df = pd.DataFrame(ROWS)
    real = df[df.study == "Section 5.1 real persistent events"]
    pivot = real.pivot_table(index=["series", "event_id", "event_start"] if "event_start" in real else ["series", "event_id"],
                             columns=["policy", "metric"], values="value")
    # Event coordinates are carried by eligibility; construct an explicit event-level table instead.
    meta = real[["series", "file", "event_id", "cohort", "original_selected_69"]].drop_duplicates()
    values = real.pivot_table(index=["series", "file", "event_id"], columns=["policy", "metric"], values="value").reset_index()
    values.columns = ["_".join(c).strip("_") if isinstance(c, tuple) else c for c in values.columns]
    values = meta.merge(values, on=["series", "file", "event_id"])
    elig = pd.DataFrame(ELIGIBILITY)
    em = elig[elig.study == "Section 5.1 real persistent events"][["series", "event_id", "event_length"]].drop_duplicates()
    values = values.merge(em, on=["series", "event_id"])
    rng = np.random.default_rng(20261229)
    summaries = []
    groups = [("selected_69", values[values.original_selected_69]),
              ("all_161_candidates", values),
              ("sensitivity_internal_head_from_161", values[values.rolling_event_internal_head > 0.5])]
    for name, group in groups:
        for duration, sub in (("all", group), ("512-1023", group[group.event_length < 1024]),
                              (">=1024", group[group.event_length >= 1024])):
            if not len(sub):
                continue
            series = sub.series.unique()
            draws = rng.integers(0, len(series), (20000, len(series)))
            for metric in ("window_overlap_tail", "event_internal_tail", "forward_point_tail"):
                sr, rr = f"static_{metric}", f"rolling_{metric}"
                pair = sub[[sr, rr]].dropna()
                if not len(pair):
                    continue
                delta = pair[rr] - pair[sr]
                paired = sub[["series", sr, rr]].dropna()
                paired["delta"] = paired[rr] - paired[sr]
                per_series = paired.groupby("series").agg(count=("delta", "size"), total=("delta", "sum")).reindex(series).fillna(0)
                counts = per_series["count"].to_numpy()[draws].sum(axis=1)
                totals = per_series["total"].to_numpy()[draws].sum(axis=1)
                boot = np.divide(totals, counts, out=np.full(len(draws), np.nan), where=counts > 0)
                summaries.append({"cohort": name, "duration": duration, "metric": metric,
                                  "n_events": len(pair), "n_series": sub.series.nunique(),
                                  "static_mean": pair[sr].mean(), "rolling_mean": pair[rr].mean(),
                                  "paired_rolling_minus_static": delta.mean(),
                                  "cluster_bootstrap95_low": float(np.nanquantile(boot, .025)),
                                  "cluster_bootstrap95_high": float(np.nanquantile(boot, .975))})
    pd.DataFrame(summaries).to_csv(OUT / "REALDATA_STRICT_SUMMARY.csv", index=False)


def finalize() -> None:
    columns = ["study", "source_item", "cohort", "original_selected_69", "series", "file", "event_id", "seed",
               "event_start", "event_end_exclusive", "W", "stride", "C", "k", "calibration", "representation",
               "policy", "metric", "value", "n_evaluable", "n_detected", "n_total", "status", "threshold",
               "n_score_post_event", "n_detected_score_post_event", "reported_original_value",
               "original_reproduction_difference", "duration", "fixed_score_trajectory"]
    events = pd.DataFrame(ELIGIBILITY)
    coords = events[["study", "series", "event_id", "event_start", "event_end_exclusive"]].drop_duplicates()
    comparison = pd.DataFrame(ROWS).merge(coords, on=["study", "series", "event_id"], how="left")
    for col in columns:
        if col not in comparison:
            comparison[col] = np.nan
    comparison = comparison[columns + [c for c in comparison.columns if c not in columns]]
    comparison.to_csv(OUT / "RETENTION_METRIC_COMPARISON.csv", index=False)
    eligibility_columns = ["study", "source_item", "cohort", "original_selected_69", "series", "file", "event_id", "seed",
                           "event_start", "event_end_exclusive", "event_length", "event_midpoint", "W", "stride", "C", "k",
                           "n_overlap_windows", "n_overlap_head", "n_overlap_tail", "n_overlap_support_crosses_end",
                           "n_overlap_score_post_event", "n_tail_score_post_event", "tail_score_post_event_fraction",
                           "n_event_internal_windows", "n_event_internal_head", "n_event_internal_tail",
                           "n_forward_points", "n_forward_head_points", "n_forward_tail_points", "forward_point_coverage"] + \
                          [f"{m}_status" for m in METRICS]
    for col in eligibility_columns:
        if col not in events:
            events[col] = np.nan
    events[eligibility_columns].to_csv(OUT / "EVENT_ELIGIBILITY_REPORT.csv", index=False)
    summary = comparison.groupby(["study", "source_item", "cohort", "calibration", "representation", "policy", "metric"], dropna=False).agg(
        n_rows=("value", "size"), n_evaluable=("value", "count"), mean_recall=("value", "mean"),
        detected=("n_detected", "sum"), evaluable_support=("n_evaluable", "sum"),
        post_event_support=("n_score_post_event", "sum"), post_event_detected=("n_detected_score_post_event", "sum")).reset_index()
    summary["pooled_recall"] = summary.detected / summary.evaluable_support
    summary.to_csv(OUT / "RETENTION_SUMMARY.csv", index=False)
    real_inference()
    print(f"saved {len(comparison)} metric rows and {len(events)} event eligibility rows", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("real", "figure4", "table3", "threshold", "adaptation", "verification", "finalize", "all"), default="all")
    args = parser.parse_args()
    started = time.time()
    if args.part in ("real", "all"):
        real_data()
    if args.part in ("figure4", "all"):
        figure4()
    if args.part in ("table3", "all"):
        table3()
    if args.part in ("threshold", "all"):
        threshold_only()
    if args.part in ("adaptation", "all"):
        adaptation_arms()
    if args.part in ("verification", "all"):
        verification()
    if args.part in ("finalize", "all"):
        finalize()
    print(f"elapsed {time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
