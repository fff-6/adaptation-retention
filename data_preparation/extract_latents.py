"""Extract and cache MOMENT-1-base patch latents (GPU, one-off).

Usage:
  python data_preparation/extract_latents.py --suite synthetic/v4b
  python data_preparation/extract_latents.py --tsbadu          # 350 benchmark series

Writes <name>_latents/*.npz next to the input suite, or data/tsbadu_latents/
for the benchmark. Skip this step if you downloaded the cache archive (DATA.md).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(os.environ.get("ADRD_REPO", Path(__file__).resolve().parents[1]))
DATA = Path(os.environ.get("ADRD_DATA", REPO / "data"))
sys.path.insert(0, str(REPO / "src"))
from driftgate.latents import extract_latents  # noqa: E402
from driftgate.tsb import load_univariate, official_eval_files  # noqa: E402

WINDOW, STRIDE, BATCH = 512, 32, 64


def run(model, jobs) -> None:
    t0 = time.time()
    for i, (src, out, values) in enumerate(jobs):
        if out.exists():
            continue
        lat, starts = extract_latents(model, values, WINDOW, STRIDE, BATCH)
        np.savez_compressed(out, lat=lat, starts=starts)
        if (i + 1) % 10 == 0:
            print(f"[cache] {i + 1}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="", help="relative suite dir, e.g. synthetic/v4b")
    ap.add_argument("--tsbadu", action="store_true", help="350 TSB-AD-U eval series")
    args = ap.parse_args()

    from momentfm import MOMENTPipeline
    model = MOMENTPipeline.from_pretrained("AutonLab/MOMENT-1-base",
                                           model_kwargs={"task_name": "reconstruction"})
    model.init()
    model.eval().to("cuda")

    if args.tsbadu:
        out_dir = DATA / "tsbadu_latents"
        out_dir.mkdir(parents=True, exist_ok=True)
        jobs = []
        for name in sorted(official_eval_files()):
            stem = Path(name).stem
            values, _ = load_univariate(name)
            jobs.append((None, out_dir / f"{stem}.npz", values))
    else:
        suite = DATA / args.suite
        out_dir = DATA / f"{args.suite}_latents"
        out_dir.mkdir(parents=True, exist_ok=True)
        jobs = [(f, out_dir / f.name, np.load(f)["values"]) for f in sorted(suite.glob("*.npz"))]
    run(model, jobs)
    print(f"[cache] done -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
