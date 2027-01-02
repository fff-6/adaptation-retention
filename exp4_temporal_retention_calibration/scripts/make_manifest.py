"""Validate final deliverables and write hashes/run manifest."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1]
REPO = OUT.parent
WORKSPACE = REPO.parent
REQUIRED = [
    "TEMPORAL_RETENTION_AUDIT.md", "RETENTION_METRIC_COMPARISON.csv", "EVENT_ELIGIBILITY_REPORT.csv",
    "CALIBRATION_MECHANISM_REPORT.md", "CALIBRATION_EXPERIMENT_RESULTS.csv", "NEIGHBOR_DISTANCE_AUDIT.csv",
    "RUN_MANIFEST.csv", "REPRODUCIBILITY.md", "EXPERIMENT_HANDOFF.md",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def directory_digest(path: Path) -> str:
    h = hashlib.sha256()
    for file in sorted(path.glob("*.npz")):
        h.update(file.name.encode("utf-8"))
        h.update(sha256(file).encode("ascii"))
    return h.hexdigest()


def validate() -> dict:
    for name in REQUIRED:
        if name != "RUN_MANIFEST.csv":
            assert (OUT / name).is_file() and (OUT / name).stat().st_size > 0, name
    comparison = pd.read_csv(OUT / "RETENTION_METRIC_COMPARISON.csv")
    eligibility = pd.read_csv(OUT / "EVENT_ELIGIBILITY_REPORT.csv")
    real_check = pd.read_csv(OUT / "REALDATA_REPRODUCTION_CHECK.csv")
    table3 = pd.read_csv(OUT / "TABLE3_REPRODUCTION_CHECK.csv")
    verification = pd.read_csv(OUT / "VERIFICATION_REPRODUCTION_CHECK.csv")
    calibration = pd.read_csv(OUT / "CALIBRATION_EXPERIMENT_RESULTS.csv")
    calibration_check = pd.read_csv(OUT / "CALIBRATION_ORIGINAL_REPRODUCTION_CHECK.csv")
    distances = pd.read_csv(OUT / "NEIGHBOR_DISTANCE_AUDIT.csv")
    real_fpr = pd.read_csv(OUT / "REALDATA_FPR_COMPARISON.csv")
    assert len(comparison) == 4170
    assert comparison.value.notna().all()
    assert len(eligibility) == 492
    status_columns = [c for c in eligibility if c.endswith("_status")]
    assert (eligibility[status_columns] == "evaluable").all().all()
    real_events = eligibility[eligibility.study == "Section 5.1 real persistent events"]
    assert len(real_events) == 161 and int(real_events.original_selected_69.sum()) == 69
    assert real_check.difference.abs().max() < 1e-12
    assert (table3.tail_recall_reported - table3.tail_recall_recomputed).abs().max() < 1e-12
    assert verification.difference.abs().max() < 1e-12
    assert calibration_check.threshold_difference.abs().max() < 1e-12
    assert calibration_check.tail_recall_difference.abs().max() < 1e-12
    assert (real_fpr.window_fpr - real_fpr.reported_window_fpr).abs().max() < 1e-12
    assert len(calibration) == 760 and calibration.seed.nunique() == 20
    assert calibration.event_internal_tail_recall.notna().all()
    strict = calibration[~calibration.fixed_original_trajectory]
    assert strict.reference_query_support_disjoint.all()
    assert len(distances) == 145920
    distance_counts = distances.groupby(["experiment_family", "background", "seed", "stride", "k",
                                         "reference_size", "query_id"]).size()
    expected = distances.groupby(["experiment_family", "background", "seed", "stride", "k",
                                  "reference_size", "query_id"]).reference_size.first()
    assert distance_counts.equals(expected)
    strict_distances = distances[~distances.experiment_family.str.startswith("fixed")]
    assert (strict_distances.support_overlap_points == 0).all()
    assert (strict_distances.reference_end_inclusive < strict_distances.query_start).all()
    original_r8 = calibration[(calibration.experiment_family == "fixed_original_k_reference") &
                              (calibration.k == 5) & (calibration.reference_size == 8)]
    assert (original_r8.n_queries_same_phase_below_k == 16).all()
    assert (original_r8.kth_neighbor_opposite_grid_fraction == 1).all()
    protected = json.loads((REPO / "exp1_temporal_consistency" / "results" / "protected_manuscript_hashes.json").read_text(encoding="utf-8"))
    missing_protected = [path for path in protected if not Path(path).is_file()]
    matched_protected = [path for path, expected_hash in protected.items() if Path(path).is_file() and sha256(Path(path)) == expected_hash]
    mismatches = [path for path, expected_hash in protected.items() if Path(path).is_file() and sha256(Path(path)) != expected_hash]
    figures = sorted((OUT / "figures").glob("*.pdf")) + sorted((OUT / "figures").glob("*.png"))
    assert len(figures) == 8
    return {
        "status": "passed", "required_deliverables": True, "manuscript_written_by_this_experiment": False,
        "old_manuscript_snapshot_is_not_run_baseline": True, "old_snapshot_matching_files": matched_protected,
        "old_snapshot_different_files": mismatches, "old_snapshot_missing_files": missing_protected,
        "retention_metric_rows": len(comparison), "event_support_rows": len(eligibility),
        "real_candidate_events": len(real_events), "real_selected_events": int(real_events.original_selected_69.sum()),
        "unevaluable_metric_rows": int(comparison.value.isna().sum()),
        "real_max_original_recall_error": float(real_check.difference.abs().max()),
        "real_max_original_window_fpr_error": float((real_fpr.window_fpr - real_fpr.reported_window_fpr).abs().max()),
        "table3_max_original_recall_error": float((table3.tail_recall_reported - table3.tail_recall_recomputed).abs().max()),
        "verification_max_error": float(verification.difference.abs().max()),
        "calibration_max_threshold_error": float(calibration_check.threshold_difference.abs().max()),
        "calibration_runs": len(calibration), "neighbor_distance_rows": len(distances),
        "distance_matrices_complete": True, "strict_supports_disjoint": True,
        "figure_files": len(figures),
        "minimum_forward_point_coverage": float(eligibility.forward_point_coverage.min()),
    }


def main() -> None:
    timestamp = datetime.now(timezone.utc).isoformat()
    report = validate()
    report["validated_utc"] = timestamp
    (OUT / "VALIDATION_REPORT.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    rows = []
    runs = [
        ("run_01", "python scripts/run_retention_audit.py --part all", "archive; cached latents; synthetic NPZ; historical results", "RETENTION_METRIC_COMPARISON.csv;EVENT_ELIGIBILITY_REPORT.csv;retention audits"),
        ("run_02", "python scripts/run_calibration_experiments.py", "v6 seeds60-79; frozen CALIBRATION_PROTOCOL.md", "CALIBRATION_EXPERIMENT_RESULTS.csv;NEIGHBOR_DISTANCE_AUDIT.csv"),
        ("run_03", "python scripts/analyze_and_plot.py", "run_01;run_02", "figures;summary tables;ANALYSIS_SUMMARY.json"),
        ("run_04", "python -m unittest discover -s tests -v && python scripts/make_manifest.py", "all final deliverables; protected manuscript hashes", "VALIDATION_REPORT.json;RUN_MANIFEST.csv"),
    ]
    for run_id, command, inputs, outputs in runs:
        rows.append({"record_type": "run", "run_id": run_id, "script_or_role": command.split()[1],
                     "command": command, "input_dependencies": inputs, "output_path": outputs,
                     "rows": np.nan, "bytes": np.nan, "sha256": "", "status": "completed", "created_utc": timestamp})
    input_rows = [
        ("paper_reproducibility/research_artifacts_2026-12-30.zip", "file"),
        ("data/synthetic/v4b", "npz_directory"), ("data/synthetic/v4b_latents", "npz_directory"),
        ("data/synthetic/v6", "npz_directory"), ("data/synthetic/v7", "npz_directory"),
        ("data/tsbadu_latents", "large_directory"),
    ]
    for i, (relative, kind) in enumerate(input_rows, start=1):
        path = WORKSPACE / relative
        if kind == "file":
            digest, size, count = sha256(path), path.stat().st_size, 1
            status = "sha256"
        elif kind == "npz_directory":
            files = list(path.glob("*.npz"))
            digest, size, count = directory_digest(path), sum(f.stat().st_size for f in files), len(files)
            status = "aggregate_filename_and_file_sha256"
        else:
            files = list(path.glob("*.npz"))
            digest, size, count = "", sum(f.stat().st_size for f in files), len(files)
            status = "large_cache_size_and_count_only"
        rows.append({"record_type": "input", "run_id": f"input_{i:02d}", "script_or_role": kind,
                     "command": "", "input_dependencies": relative, "output_path": relative,
                     "rows": count, "bytes": size, "sha256": digest, "status": status, "created_utc": timestamp})
    artifacts = sorted(p for p in OUT.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                       and p.name != "RUN_MANIFEST.csv" and "cache" not in p.parts)
    for i, path in enumerate(artifacts, start=1):
        relative = path.relative_to(OUT).as_posix()
        count = np.nan
        if path.suffix == ".csv":
            with path.open("r", encoding="utf-8") as f:
                count = max(0, sum(1 for _ in f) - 1)
        rows.append({"record_type": "artifact", "run_id": f"artifact_{i:03d}", "script_or_role": "deliverable",
                     "command": "", "input_dependencies": "run_01;run_02;run_03;run_04",
                     "output_path": relative, "rows": count, "bytes": path.stat().st_size,
                     "sha256": sha256(path), "status": "present", "created_utc": timestamp})
    pd.DataFrame(rows).to_csv(OUT / "RUN_MANIFEST.csv", index=False)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    print(f"manifest rows: {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
