"""Final evidence consistency audit and run/artifact manifests."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1]
REQUIRED = [
    "EXPERIMENT_DESIGN.md", "ORIGINAL_REPLAY_AUDIT.md", "RUN_MANIFEST.csv",
    "STREAM_LEVEL_RESULTS.csv", "PAIRED_COMPARISON.csv", "STATISTICAL_ANALYSIS.md",
    "MECHANISM_ANALYSIS.md", "REPRODUCIBILITY.md", "FINAL_EXPERIMENT_REPORT.md",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_results() -> tuple[dict, pd.DataFrame]:
    for name in REQUIRED:
        if name != "RUN_MANIFEST.csv":
            assert (EXP / name).is_file() and (EXP / name).stat().st_size > 0, name
    main = pd.read_csv(EXP / "STREAM_LEVEL_RESULTS.csv")
    robust = pd.read_csv(EXP / "ROBUST_STREAM_LEVEL_RESULTS.csv")
    results = pd.concat([main, robust], ignore_index=True)
    pairs = pd.read_csv(EXP / "PAIRED_COMPARISON.csv")
    assert len(main) == 4860 and len(robust) == 3564 and len(results) == 8424
    assert results.stream_id.nunique() == 540 and main.stream_id.nunique() == 540
    assert robust.stream_id.nunique() == 108 and len(pairs) == 2808
    keys = ["experiment", "config_id", "stream_id", "B", "arm"]
    assert not results.duplicated(keys).any()
    assert not pairs.duplicated(["experiment", "config_id", "stream_id", "B"]).any()
    assert results.event_internal_evaluable.all()
    for metric in ("event_internal_tail", "forward_point_tail", "window_overlap_tail"):
        assert results[metric].notna().all() and results[metric].between(0, 1).all()
    for metric in ("pre_update_contamination_time_mean", "memory_contamination_time_mean",
                   "normal_window_fpr", "normal_forward_point_fpr"):
        assert results[metric].between(0, 1).all()
    assert (results[results.arm == "A_no_verification"].actual_queries == 0).all()
    for (_, _, _, _), group in results.groupby(keys[:-1]):
        b = group[group.arm == "B_verification_no_propagation"].iloc[0]
        c = group[group.arm == "C_matched_query_propagation"].iloc[0]
        assert b.actual_queries == c.actual_queries
        assert b.query_candidate_indices == c.query_candidate_indices
        assert b.scheduled_query_opportunities == c.scheduled_query_opportunities
    trajectory_rows = []
    for row in results.itertuples(index=False):
        path = EXP / row.trajectory_path
        assert path.is_file(), path
        with np.load(path, allow_pickle=False) as d:
            assert set(d.files) == {"windows", "decisions", "metadata"}
            windows = d["windows"]
            decisions = d["decisions"]
            assert np.all(windows["score_available_at"] == windows["start"] + 512)
            json.loads(str(d["metadata"]))
        trajectory_rows.append({"trajectory_path": row.trajectory_path, "bytes": path.stat().st_size,
                                "n_windows": len(windows), "n_decisions": len(decisions), "sha256": sha256(path)})
    trajectories = pd.DataFrame(trajectory_rows)
    assert len(trajectories) == 8424
    trajectories.to_csv(EXP / "TRAJECTORY_MANIFEST.csv", index=False)
    summary = pd.read_csv(EXP / "STATISTICAL_SUMMARY.csv")
    confirm = summary[(summary.analysis_level == "confirmatory_overall") & (summary.group == "B8_all540") &
                      (summary.metric.isin(["event_internal_tail", "forward_point_tail"]))]
    assert len(confirm) == 2 and (confirm.n_streams == 540).all()
    figures = list((EXP / "FIGURES").glob("*.pdf")) + list((EXP / "FIGURES").glob("*.png"))
    assert len(figures) == 12
    assert (EXP / "FIGURE_DATA").is_dir()
    report = {
        "status": "passed", "manuscript_written_by_this_experiment": False,
        "independent_streams": 540, "robustness_streams": 108, "main_runs": len(main),
        "robustness_runs": len(robust), "total_runs": len(results), "paired_comparisons": len(pairs),
        "verified_trajectory_files": len(trajectories), "safe_npz_without_pickle": True,
        "query_pairs_identical": True, "all_strict_events_evaluable": True,
        "figure_files": len(figures), "confirmatory_bootstrap_streams": 540,
    }
    return report, trajectories


def main() -> None:
    timestamp = datetime.now(timezone.utc).isoformat()
    report, trajectories = validate_results()
    report["validated_utc"] = timestamp
    (EXP / "EVIDENCE_VALIDATION.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    runs = [
        ("run_01", "python scripts/generate_streams.py", "540 independent streams and query schedules"),
        ("run_02", "python scripts/extract_moment_small.py --pilot --workers 3 && python scripts/run_experiments.py --mode pilot --workers 3", "pilot and VUS checks"),
        ("run_03", "python scripts/extract_moment_small.py --workers 16", "540 MOMENT-small latent caches"),
        ("run_04", "python scripts/run_experiments.py --mode main --workers 8", "4860 main runs"),
        ("run_05", "python scripts/run_experiments.py --mode robust --workers 8", "3564 robustness runs"),
        ("run_06", "python scripts/build_paired_analysis.py && python scripts/plot_results.py && python scripts/write_reports.py", "paired statistics, mechanisms, figures, reports"),
        ("run_07", "python scripts/make_manifest.py", "final evidence audit"),
    ]
    rows = []
    for run_id, command, outputs in runs:
        rows.append({"record_type": "run", "run_id": run_id, "command": command, "input_dependencies": "frozen EXPERIMENT_DESIGN.md",
                     "output_path": outputs, "rows": np.nan, "bytes": np.nan, "sha256": "",
                     "status": "completed", "created_utc": timestamp})
    inputs = [("data/streams", 540), ("data/moment_small_latents", 540),
              ("data/STREAM_GENERATION_PARAMETERS.csv", 540), ("data/QUERY_SCHEDULES.csv", 9)]
    for i, (relative, count) in enumerate(inputs, 1):
        path = EXP / relative
        files = list(path.glob("*.npz")) if path.is_dir() else [path]
        digest = sha256(path) if path.is_file() else ""
        rows.append({"record_type": "input", "run_id": f"input_{i:02d}", "command": "",
                     "input_dependencies": relative, "output_path": relative, "rows": count,
                     "bytes": sum(f.stat().st_size for f in files), "sha256": digest,
                     "status": "file_sha256" if path.is_file() else "directory_count_and_size", "created_utc": timestamp})
    artifacts = sorted(p for p in EXP.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                       and "trajectories" not in p.parts and "streams" not in p.parts
                       and "moment_small_latents" not in p.parts and p.name != "RUN_MANIFEST.csv")
    for i, path in enumerate(artifacts, 1):
        rows.append({"record_type": "artifact", "run_id": f"artifact_{i:03d}", "command": "",
                     "input_dependencies": "run_01;run_02;run_03;run_04;run_05;run_06;run_07",
                     "output_path": path.relative_to(EXP).as_posix(), "rows": np.nan,
                     "bytes": path.stat().st_size, "sha256": sha256(path), "status": "present", "created_utc": timestamp})
    pd.DataFrame(rows).to_csv(EXP / "RUN_MANIFEST.csv", index=False)
    print(json.dumps(report, indent=2), flush=True)
    print(f"manifest runs/inputs/artifacts: {len(rows)}; trajectory rows: {len(trajectories)}")


if __name__ == "__main__":
    main()
