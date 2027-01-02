"""Build stream-paired contrasts, bootstrap inference, and mechanism tables."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

EXP = Path(__file__).resolve().parents[1]
FIG_DATA = EXP / "FIGURE_DATA"
FIG_DATA.mkdir(exist_ok=True)
METRICS = [
    "event_internal_tail", "forward_point_tail", "window_overlap_tail", "event_internal_head",
    "forward_point_head", "window_overlap_head", "pre_update_contamination_time_mean",
    "memory_contamination_time_mean", "anomalous_writes", "normal_writes", "erroneous_write_rate",
    "normal_candidate_rejection_rate", "normal_window_fpr", "normal_forward_point_fpr",
    "post_shift_window_fpr", "post_shift_forward_point_fpr", "vus_pr_forward", "vus_pr_retro_offline",
    "event_recall", "detection_delay", "margin_internal_tail_mean", "event_internal_score_ratio",
    "window_overlap_score_ratio", "memory_span_time_mean", "anomalous_neighbors_internal_tail_mean",
    "normal_neighbors_internal_tail_mean", "nearest_distance_internal_tail_mean",
    "blocked_anomalous_candidates", "blocked_normal_candidates", "propagation_matched_windows",
]
META = ["duration", "strength", "background", "anomaly_shape", "gamma", "seed_index", "seed",
        "representation", "capacity", "k", "calibration", "tau", "horizon", "model_version"]


def load_results() -> pd.DataFrame:
    main = pd.read_csv(EXP / "STREAM_LEVEL_RESULTS.csv")
    robust = pd.read_csv(EXP / "ROBUST_STREAM_LEVEL_RESULTS.csv")
    results = pd.concat([main, robust], ignore_index=True)
    assert len(main) == 4860 and main.stream_id.nunique() == 540
    assert len(robust) == 3564 and robust.stream_id.nunique() == 108
    assert len(results) == 8424 and results.stream_id.nunique() == 540
    return results


def build_pairs(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (experiment, config_id, budget), group in results.groupby(["experiment", "config_id", "B"], sort=True):
        b = group[group.arm == "B_verification_no_propagation"].set_index("stream_id").sort_index()
        c = group[group.arm == "C_matched_query_propagation"].set_index("stream_id").sort_index()
        assert b.index.equals(c.index)
        assert len(b) in (108, 540)
        for stream_id in b.index:
            row = {"experiment": experiment, "config_id": config_id, "B": budget, "stream_id": stream_id}
            for key in META:
                row[key] = b.loc[stream_id, key]
            row["actual_queries"] = int(c.loc[stream_id, "actual_queries"])
            row["scheduled_query_opportunities"] = int(c.loc[stream_id, "scheduled_query_opportunities"])
            for metric in METRICS:
                bv, cv = b.loc[stream_id, metric], c.loc[stream_id, metric]
                row[f"B_{metric}"] = bv
                row[f"C_{metric}"] = cv
                row[f"delta_{metric}"] = cv - bv
            q = max(row["actual_queries"], 1)
            row["delta_tail_per_query"] = row["delta_event_internal_tail"] / q
            row["delta_contamination_per_query"] = row["delta_pre_update_contamination_time_mean"] / q
            row["delta_fpr_per_query"] = row["delta_normal_forward_point_fpr"] / q
            row["delta_vus_per_query"] = row["delta_vus_pr_forward"] / q
            rows.append(row)
    pairs = pd.DataFrame(rows)
    assert len(pairs) == 2808
    return pairs


def mechanism_details(pairs: pd.DataFrame) -> pd.DataFrame:
    records = []
    for row in pairs.itertuples(index=False):
        with np.load(EXP / "data" / "streams" / f"{row.stream_id}.npz", allow_pickle=False) as s:
            labels = s["anomaly_label"]
        a = int(np.flatnonzero(labels)[0])
        b = int(np.flatnonzero(labels)[-1]) + 1
        midpoint = (a + b) / 2
        traces = {}
        for arm, prefix in (("B_verification_no_propagation", "B"), ("C_matched_query_propagation", "C")):
            path = EXP / row.experiment / "unused"
            trajectory = EXP / "trajectories" / row.experiment / row.config_id / f"{row.stream_id}_B{row.B}_{arm}.npz"
            with np.load(trajectory, allow_pickle=False) as d:
                traces[prefix] = pd.DataFrame(d["windows"]).set_index("window")
        bw, cw = traces["B"], traces["C"]
        assert bw.index.equals(cw.index)
        availability = bw.score_available_at.to_numpy()
        internal = (availability >= a) & (availability < b)
        tail = internal & (availability >= midpoint)
        balarm = bw.alarm.to_numpy(bool)
        calarm = cw.alarm.to_numpy(bool)
        score_delta = cw.raw_score.to_numpy() - bw.raw_score.to_numpy()
        normal_write_delta = row.delta_normal_writes
        post_fpr_delta = row.delta_post_shift_forward_point_fpr
        records.append({
            "experiment": row.experiment, "config_id": row.config_id, "B": row.B, "stream_id": row.stream_id,
            "duration": row.duration, "strength": row.strength, "background": row.background,
            "anomaly_shape": row.anomaly_shape, "representation": row.representation,
            "new_alarms_internal": int(np.sum(calarm & ~balarm & internal)),
            "cleared_alarms_internal": int(np.sum(balarm & ~calarm & internal)),
            "new_alarms_internal_tail": int(np.sum(calarm & ~balarm & tail)),
            "cleared_alarms_internal_tail": int(np.sum(balarm & ~calarm & tail)),
            "max_absolute_score_change_internal": float(np.max(np.abs(score_delta[internal]))),
            "mean_score_change_internal": float(np.mean(score_delta[internal])),
            "mean_score_change_internal_tail": float(np.mean(score_delta[tail])),
            "mean_kth_distance_change_tail": float(np.mean(cw.raw_score.to_numpy()[tail] - bw.raw_score.to_numpy()[tail])),
            "mean_pre_contamination_change_tail": float(np.mean(cw.pre_update_contamination.to_numpy()[tail] - bw.pre_update_contamination.to_numpy()[tail])),
            "mean_anomalous_neighbor_change_tail": float(np.mean(cw.anomalous_neighbor_count.to_numpy()[tail] - bw.anomalous_neighbor_count.to_numpy()[tail])),
            "mean_normal_neighbor_change_tail": float(np.mean(cw.normal_neighbor_count.to_numpy()[tail] - bw.normal_neighbor_count.to_numpy()[tail])),
            "score_no_change": bool(np.max(np.abs(score_delta[internal])) < 1e-12),
            "score_improved_without_new_alarm": bool(np.mean(score_delta[internal]) > 1e-12 and not np.any(calarm & ~balarm & internal)),
            "threshold_crossing_benefit": bool(np.any(calarm & ~balarm & internal)),
            "normal_adaptation_restricted": bool(row.background != "none" and normal_write_delta < 0 and post_fpr_delta > 0),
            "identical_internal_alarms": bool(np.array_equal(balarm[internal], calarm[internal])),
        })
    details = pd.DataFrame(records)
    details.to_csv(EXP / "MECHANISM_PAIRED_DETAILS.csv", index=False)
    return details


def summarize_group(group: pd.DataFrame, level: str, name: str, rng: np.random.Generator) -> list[dict]:
    draw_cache = {}
    rows = []
    for metric in METRICS:
        values = group[f"delta_{metric}"].dropna().to_numpy(float)
        if not len(values):
            continue
        if len(values) not in draw_cache:
            draw_cache[len(values)] = rng.integers(0, len(values), (20000, len(values)))
        draws = draw_cache[len(values)]
        mean = values.mean()
        boot = values[draws].mean(axis=1)
        ci95 = np.quantile(boot, [.025, .975])
        ci90 = np.quantile(boot, [.05, .95])
        rows.append({
            "analysis_level": level, "group": name, "metric": metric, "n_streams": len(values),
            "mean_delta": mean, "median_delta": np.median(values), "std_delta": values.std(ddof=1) if len(values) > 1 else np.nan,
            "q1_delta": np.quantile(values, .25), "q3_delta": np.quantile(values, .75),
            "ci95_low": ci95[0], "ci95_high": ci95[1], "ci90_low": ci90[0], "ci90_high": ci90[1],
            "improved_fraction": np.mean(values > 0), "unchanged_fraction": np.mean(values == 0),
            "declined_fraction": np.mean(values < 0), "practical_improvement_fraction": np.mean(values > .05),
            "practical_decline_fraction": np.mean(values < -.05),
            "equivalent_within_005": bool(ci90[0] >= -.05 and ci90[1] <= .05) if metric in
                {"event_internal_tail", "forward_point_tail"} else np.nan,
        })
    return rows


def statistical_summary(pairs: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(20270102)
    rows = []
    main = pairs[pairs.experiment == "main"]
    for budget in (4, 8, 16):
        level = "confirmatory_overall" if budget == 8 else "sensitivity_B"
        rows += summarize_group(main[main.B == budget], level, f"B{budget}_all540", rng)
    primary = main[main.B == 8]
    for factor in ("duration", "strength", "background", "anomaly_shape"):
        for value, group in primary.groupby(factor):
            rows += summarize_group(group, f"heterogeneity_{factor}", str(value), rng)
    for keys, group in primary.groupby(["duration", "strength", "background", "anomaly_shape"]):
        rows += summarize_group(group, "heterogeneity_cell", "|".join(map(str, keys)), rng)
    for config, group in pairs[pairs.experiment == "robust"].groupby("config_id"):
        rows += summarize_group(group, "robustness_config", config, rng)
    summary = pd.DataFrame(rows)
    summary.to_csv(EXP / "STATISTICAL_SUMMARY.csv", index=False)
    return summary


def mechanism_analysis(pairs: pd.DataFrame, details: pd.DataFrame) -> pd.DataFrame:
    merged = pairs.merge(details, on=["experiment", "config_id", "B", "stream_id", "duration", "strength",
                                      "background", "anomaly_shape", "representation"], validate="one_to_one")
    rows = []
    for (experiment, config_id, budget), group in merged.groupby(["experiment", "config_id", "B"]):
        x = group.delta_pre_update_contamination_time_mean.to_numpy()
        y = group.delta_event_internal_tail.to_numpy()
        rho = spearmanr(x, y).statistic if np.std(x) and np.std(y) else np.nan
        rows.append({"experiment": experiment, "config_id": config_id, "B": budget, "n": len(group),
                     "spearman_contamination_delta_vs_tail_delta": rho,
                     "score_no_change_fraction": group.score_no_change.mean(),
                     "score_improved_without_new_alarm_fraction": group.score_improved_without_new_alarm.mean(),
                     "threshold_crossing_benefit_fraction": group.threshold_crossing_benefit.mean(),
                     "identical_internal_alarms_fraction": group.identical_internal_alarms.mean(),
                     "normal_adaptation_restricted_fraction": group.normal_adaptation_restricted.mean(),
                     "mean_new_alarms_tail": group.new_alarms_internal_tail.mean(),
                     "mean_cleared_alarms_tail": group.cleared_alarms_internal_tail.mean(),
                     "mean_neighbor_anomaly_change_tail": group.mean_anomalous_neighbor_change_tail.mean(),
                     "mean_neighbor_normal_change_tail": group.mean_normal_neighbor_change_tail.mean()})
    out = pd.DataFrame(rows)
    out.to_csv(EXP / "MECHANISM_SUMMARY.csv", index=False)
    merged.to_csv(FIG_DATA / "paired_mechanism_main_and_robust.csv", index=False)
    return out


def main() -> None:
    results = load_results()
    pairs = build_pairs(results)
    pairs.to_csv(EXP / "PAIRED_COMPARISON.csv", index=False)
    details = mechanism_details(pairs)
    summary = statistical_summary(pairs)
    mechanism_analysis(pairs, details)
    pairs.to_csv(FIG_DATA / "paired_comparison_all.csv", index=False)
    summary.to_csv(FIG_DATA / "statistical_summary_all.csv", index=False)
    print(f"saved {len(pairs)} pairs, {len(details)} mechanism rows, {len(summary)} statistical rows")


if __name__ == "__main__":
    main()
