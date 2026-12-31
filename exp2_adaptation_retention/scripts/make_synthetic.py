"""Regenerate the synthetic suites used in the controlled experiments (Section 5).

Writes npz streams (values + labels) under data/synthetic/. CPU-only, a few
minutes. Latent caches (v2_latents, v4b_latents) require a separate encoder
pass and are distributed via the data archive (see DATA.md).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(os.environ.get("ADRD_REPO", Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get("ADRD_DATA", REPO / "data"))
sys.path.insert(0, str(REPO / "src"))

from driftgate.synthetic import (generate_suite_v2, generate_suite_v4b,  # noqa: E402
                                 generate_suite_v6, generate_suite_v7)

SUITES = {
    # Anomaly Duration and Drift
    "v2": (generate_suite_v2, dict(per_group=5)),
    # Prolonged Anomalies (matched construction, 1024/2048-point events)
    "v4b": (generate_suite_v4b, dict(per_group=5)),
    # Anomaly Duration and Memory Capacity (multi-duration, 20 seeds)
    "v6": (generate_suite_v6, dict(per_group=20)),
    # Benign Distribution Shifts
    "v7": (generate_suite_v7, dict(per_group=5)),
}


def main() -> None:
    for name, (fn, kw) in SUITES.items():
        out = DATA / "synthetic" / name
        if out.exists() and any(out.glob("*.npz")):
            print(f"[skip] {name}: already populated ({out})")
            continue
        paths = fn(out, **kw)
        print(f"[done] {name}: {len(paths)} streams -> {out}")


if __name__ == "__main__":
    main()
