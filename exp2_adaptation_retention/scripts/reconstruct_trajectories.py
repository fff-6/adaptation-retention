"""Reconstruct time-aligned Section 5 trajectories from existing v2 features."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("ADRD_REPO", Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get("ADRD_DATA", ROOT / "data"))
sys.path.insert(0, str(ROOT / "legacy"))
import m4_r041_timescale as r041  # noqa: E402

OUT = Path(__file__).resolve().parent.parent
SUITE = DATA / "synthetic" / "v2"
CACHE = DATA / "synthetic" / "v2_latents"
CAP = 32
PREFILL_END = 1024
WINDOW, STRIDE = 512, 32


def traces_for_file(stream_path: Path, cache_path: Path):
    with np.load(stream_path, allow_pickle=False) as s, np.load(cache_path, allow_pickle=False) as z:
        values, labels = s["values"], s["anomaly_label"]
        drift_active = s["drift_active"]
        starts = z["starts"].astype(int)
        rep = z["lat"].mean(axis=1)
        win_anom = r041.label_windows(starts, labels)
        mem_idx = np.flatnonzero(starts + WINDOW <= PREFILL_END)
        init_ids = mem_idx[-CAP:]
        initial_contam = float(win_anom[init_ids].mean()) if len(init_ids) else np.nan
        calib_mem = [(int(i), rep[i]) for i in init_ids]
        calib = np.array([r041.knn(rep[t], calib_mem) for t in mem_idx])
        threshold = float(np.quantile(calib, .95)) + 1e-12
        beta = float(np.median(calib) * 2.0)
        segments = r041.segments(labels)
        event_ids = []
        for a, b in segments:
            ids = r041.seg_windows(starts, a, b)
            if len(ids):
                event_ids.extend(ids.tolist())
        if not event_ids:
            event_start = event_end = -1
            tail_idx = np.array([], dtype=int)
        else:
            event_start, event_end = segments[0]
            ids = r041.seg_windows(starts, event_start, event_end)
            tail_idx = ids[len(ids) // 2:]

        rows_by_policy = {}
        for policy in ("static", "rolling", "beta"):
            mem = [(int(i), rep[i]) for i in init_ids]
            scores = np.full(len(rep), np.nan)
            contam_pre = np.full(len(rep), np.nan)
            contam_post = np.full(len(rep), np.nan)
            admit = np.zeros(len(rep), dtype=bool)
            occupancy = np.zeros(len(rep), dtype=int)
            normal_survival = np.full(len(rep), np.nan)
            # Chronological evaluation begins only after all prefill windows are available.
            first_eval = int(mem_idx[-1] + 1) if len(mem_idx) else 0
            init_normal_ids = {int(i) for i in init_ids if not win_anom[i]}
            for t in range(first_eval, len(rep)):
                scores[t] = r041.knn(rep[t], mem)
                contam_pre[t] = float(np.mean([win_anom[i] for i, _ in mem])) if mem else np.nan
                occupancy[t] = len(mem)
                normal_survival[t] = (sum(i in init_normal_ids for i, _ in mem) / len(init_normal_ids)
                                      if init_normal_ids else np.nan)
                do_write = policy == "rolling" or (policy == "beta" and scores[t] <= beta)
                admit[t] = do_write
                if do_write:
                    mem.append((int(t), rep[t]))
                    if len(mem) > CAP:
                        mem.pop(0)
                contam_post[t] = float(np.mean([win_anom[i] for i, _ in mem])) if mem else np.nan
            tail = scores[tail_idx] if len(tail_idx) else np.array([])
            tail_recall = float(np.mean(tail > threshold)) if len(tail) else np.nan
            valid_seg = r041.seg_windows(starts, event_start, event_end) if event_start >= 0 else np.array([], int)
            half = len(valid_seg) // 2
            head_sc = scores[valid_seg[:half]] if half else np.array([])
            tail_sc = scores[valid_seg[half:]] if len(valid_seg) - half else np.array([])
            score_ratio = float(np.mean(tail_sc) / (np.mean(head_sc) + 1e-12)) if len(head_sc) and len(tail_sc) else np.nan
            rows_by_policy[policy] = {
                "scores": scores, "contamination_pre": contam_pre, "contamination_post": contam_post,
                "admission": admit, "occupancy": occupancy, "normal_survival": normal_survival,
                "tail_recall": tail_recall, "score_ratio": score_ratio,
            }
        anomaly_intervals = [(int(a), int(b)) for a, b in segments]
        meta = {"file": stream_path.stem, "seed": int(s["seed"]),
                "drift": str(s["drift"]), "duration": str(s["duration"]),
                "initial_memory_size": int(len(init_ids)),
                "initial_anomalous_entries": int(win_anom[init_ids].sum()),
                "initial_contamination": initial_contam,
                "event_start": int(event_start), "event_end_exclusive": int(event_end + 1) if event_end >= 0 else -1,
                "anomaly_labeled_intervals": ";".join(f"{a}:{b}" for a, b in anomaly_intervals),
                "drift_onset": int(np.flatnonzero(drift_active)[0]) if np.any(drift_active) else -1,
                "threshold": threshold, "beta": beta,
                "n_windows": int(len(starts)), "prefill_window_count": int(len(mem_idx))}
        return values.copy(), labels.copy(), drift_active.copy(), starts.copy(), win_anom.copy(), rows_by_policy, meta


def main():
    files = sorted(CACHE.glob("settle_l512_*.npz"))
    summaries = []
    data = {}
    for cache in files:
        stream = SUITE / cache.name
        result = traces_for_file(stream, cache)
        values, labels, drift, starts, win_anom, traces, meta = result
        meta.update({"rolling_tail_recall": traces["rolling"]["tail_recall"],
                     "rolling_score_ratio": traces["rolling"]["score_ratio"]})
        summaries.append(meta)
        data[cache.stem] = (values, labels, drift, starts, win_anom, traces, meta)
    summary = pd.DataFrame(summaries).sort_values("seed")
    summary.to_csv(OUT / "results" / "trajectory_seed_screen.csv", index=False)
    # Predeclared representative rule: select only the seed nearest the median rolling
    # head/tail score ratio. Other seeds remain in the seed-screen CSV; no outcome-based
    # counterexample selection is used for the representative trajectory artifact.
    med = summary.rolling_score_ratio.median()
    selected = summary.iloc[(summary.rolling_score_ratio - med).abs().argsort().iloc[0]]
    case_rows = []
    npz_data = {}
    case_name, selected_row = "median_absorption", selected
    for case_name, selected_row in [(case_name, selected_row)]:
        entry = data[selected_row.file]
        values, labels, drift, starts, win_anom, traces, meta = entry
        case_rows.append({"case": case_name, **meta,
                          "selection_rule": "seed nearest to median rolling head/tail score ratio among all five eligible seeds"})
        npz_data[f"{case_name}_signal"] = values
        npz_data[f"{case_name}_labels"] = labels
        npz_data[f"{case_name}_drift_active"] = drift
        npz_data[f"{case_name}_window_starts"] = starts
        npz_data[f"{case_name}_window_anomaly_anyhit"] = win_anom
        for policy, t in traces.items():
            for key in ("scores","contamination_pre","contamination_post","admission","occupancy","normal_survival"):
                npz_data[f"{case_name}_{policy}_{key}"] = t[key]
        npz_data[f"{case_name}_threshold"] = np.asarray(meta["threshold"])
        npz_data[f"{case_name}_beta"] = np.asarray(meta["beta"])
    pd.DataFrame(case_rows).to_csv(OUT / "results" / "trajectory_case_selection.csv", index=False)
    np.savez_compressed(OUT / "results" / "anomaly_absorption_trajectory.npz", **npz_data)

    # Long window-level CSV for the selected cases and all policies.
    long_rows = []
    for case_name, selected_row in [("median_absorption", selected)]:
        values, labels, drift, starts, win_anom, traces, meta = data[selected_row.file]
        for policy, trace in traces.items():
            for t, start in enumerate(starts):
                if not np.isfinite(trace["scores"][t]):
                    continue
                long_rows.append({"case": case_name, "file": meta["file"], "seed": meta["seed"],
                                  "representation": "MOMENT pooled latent", "scorer": "cosine 5-NN",
                                  "memory_policy": policy, "window_index": t,
                                  "window_start": int(start), "window_end_inclusive": int(start + WINDOW - 1),
                                  "score_available_at": int(start + WINDOW),
                                  "window_anomaly_anyhit": bool(win_anom[t]),
                                  "window_score": float(trace["scores"][t]),
                                  "detection_threshold": meta["threshold"], "write_threshold_beta": meta["beta"],
                                  "memory_contamination_pre_update": float(trace["contamination_pre"][t]),
                                  "memory_contamination_post_update": float(trace["contamination_post"][t]),
                                  "memory_admission": bool(trace["admission"][t]),
                                  "memory_occupancy_pre_update": int(trace["occupancy"][t]),
                                  "initial_normal_reference_survival": float(trace["normal_survival"][t]),
                                  "initial_memory_size": meta["initial_memory_size"],
                                  "initial_anomalous_entries": meta["initial_anomalous_entries"],
                                  "initial_contamination_fraction": meta["initial_contamination"],
                                  "drift_onset": meta["drift_onset"],
                                  "anomaly_start": meta["event_start"], "anomaly_end_exclusive": meta["event_end_exclusive"]})
    pd.DataFrame(long_rows).to_csv(OUT / "results" / "trajectory_window_metrics.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    fig, axes = plt.subplots(4, 1, figsize=(4.3, 7.2), sharex=True)
    colors = {"static": "#0072B2", "rolling": "#D55E00", "beta": "#009E73"}
    for case_name, selected_row in [("median_absorption", selected)]:
        values, labels, drift, starts, win_anom, traces, meta = data[selected_row.file]
        x = np.arange(len(values))
        ax = axes[0]
        ax.plot(x, values, color="0.25", linewidth=.55)
        intervals = [(int(a), int(b)) for a, b in zip(
            np.flatnonzero(np.diff(np.r_[False, labels.astype(bool), False].astype(int)) == 1),
            np.flatnonzero(np.diff(np.r_[False, labels.astype(bool), False].astype(int)) == -1))]
        for ix, (a, b) in enumerate(intervals):
            ax.axvspan(a, b, color="#D55E00", alpha=.16,
                       label="Anomaly-labeled interval" if ix == 0 else None)
        if np.any(drift):
            active = np.flatnonzero(drift)
            ax.axvspan(active[0], active[-1] + 1, color="#0072B2", alpha=.10, label="Benign drift")
        ax.set_title(f"{case_name.replace('_',' ').title()} (seed {meta['seed']})", fontsize=8)
        ax.set_ylabel("Signal")
        ax.grid(True, linewidth=.3, alpha=.3)
        for policy, tr in traces.items():
            available = starts + WINDOW
            ax2 = axes[1]
            ax2.plot(available, tr["scores"], marker=".", markersize=2.5, linewidth=.8,
                     color=colors[policy], label=policy.title())
        axes[1].axhline(meta["threshold"], color="black", linestyle="--", linewidth=.8, label="95th-percentile threshold")
        axes[1].set_ylabel("Score at availability")
        axes[1].grid(True, linewidth=.3, alpha=.3)
        for policy, tr in traces.items():
            axes[2].plot(starts + WINDOW, tr["contamination_pre"], marker=".", markersize=2.5,
                              linewidth=.8, color=colors[policy], label=policy.title())
        axes[2].set_ylabel("Memory contamination\n(pre-update)")
        axes[2].set_ylim(-.05, 1.05)
        axes[2].grid(True, linewidth=.3, alpha=.3)
        for policy, tr in traces.items():
            axes[3].step(starts + WINDOW, tr["normal_survival"], where="post",
                              linewidth=.8, color=colors[policy], label=policy.title())
        axes[3].set_ylabel("Initial normal entries\nsurviving")
        axes[3].set_ylim(-.05, 1.05)
        axes[3].set_xlabel("Point index (score available after window end)")
        axes[3].grid(True, linewidth=.3, alpha=.3)
    axes[0].legend(loc="upper right", fontsize=6, frameon=False)
    axes[1].legend(loc="upper right", fontsize=5.5, frameon=False, ncol=2)
    axes[2].legend(loc="upper left", fontsize=6, frameon=False, ncol=3)
    axes[3].legend(loc="upper right", fontsize=6, frameon=False, ncol=3)
    fig.tight_layout(h_pad=.5, w_pad=.7)
    fig.savefig(OUT / "figures" / "anomaly_absorption_trajectory.pdf", bbox_inches="tight")
    plt.close(fig)
    print(pd.DataFrame(case_rows)[["case","file","initial_memory_size","initial_anomalous_entries","initial_contamination","rolling_score_ratio","rolling_tail_recall"]].to_string(index=False))


if __name__ == "__main__":
    main()
