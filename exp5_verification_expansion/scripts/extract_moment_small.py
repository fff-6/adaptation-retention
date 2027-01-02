"""Extract frozen MOMENT-1-small embeddings for the new streams, CPU only."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parent
DATA = EXP / "data"
OUT = DATA / "moment_small_latents"
_MODEL = None


def init_worker() -> None:
    global _MODEL
    import torch
    from momentfm import MOMENTPipeline
    torch.set_num_threads(1)
    _MODEL = MOMENTPipeline.from_pretrained("AutonLab/MOMENT-1-small",
                                            model_kwargs={"task_name": "reconstruction"},
                                            local_files_only=True)
    _MODEL.init()
    _MODEL.eval().to("cpu")


def extract_one(path_str: str) -> dict:
    path = Path(path_str)
    out = OUT / path.name
    if out.exists():
        with np.load(out, allow_pickle=False) as d:
            if "lat" in d and "starts" in d and d["lat"].shape[1:] == (64, 512):
                return {"stream_id": path.stem, "status": "cached", "n_windows": len(d["starts"])}
    sys.path.insert(0, str(REPO / "src"))
    from driftgate.latents import extract_latents
    with np.load(path, allow_pickle=False) as d:
        values = d["values"]
    lat, starts = extract_latents(_MODEL, values, 512, 32, batch_size=64, device="cpu")
    assert lat.shape[1:] == (64, 512)
    np.savez_compressed(out, lat=lat, starts=starts)
    return {"stream_id": path.stem, "status": "completed", "n_windows": len(starts)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.pilot:
        ids = json.loads((DATA / "PILOT_STREAM_IDS.json").read_text(encoding="utf-8"))
        files = [DATA / "streams" / f"{s}.npz" for s in ids]
    else:
        files = sorted((DATA / "streams").glob("*.npz"))
    if args.limit:
        files = files[:args.limit]
    started = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as pool:
        futures = {pool.submit(extract_one, str(p)): p for p in files}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            if len(results) % 10 == 0 or len(results) == len(files):
                print(f"MOMENT-small {len(results)}/{len(files)} elapsed={time.time()-started:.1f}s", flush=True)
    import pandas as pd
    pd.DataFrame(results).sort_values("stream_id").to_csv(DATA / "MOMENT_SMALL_EXTRACTION_MANIFEST.csv", index=False)
    print(f"extraction complete: {len(results)} streams, {time.time()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
