# Data guide

This repository ships code and aggregate result tables only. Raw series and
cached encoder representations are obtained as follows.

## 1. TSB-AD-U benchmark (350 real-world series)

**Labels and raw values** — download the official benchmark:

```bash
git clone https://github.com/TheDatumOrg/TSB-AD third_party/TSB-AD
# follow the TSB-AD README to download TSB-AD-U, then place the CSVs at:
#   data/raw/TSB-AD-U/*.csv          (or set ADRD_TSBAD_RAW / DRIFTGATE_DATA_DIR)
```

Only the 350 evaluation series listed in
`third_party/TSB-AD/Datasets/File_List/TSB-AD-U-Eva.csv` are used. CSVs are
expected to have a value column and a label column (auto-detected).

**Cached MOMENT latents** (~25 GB, `data/tsbadu_latents/*.npz`; each file holds
`lat` patch latents and `starts` window starts for W=512, adaptive stride):

- Option A (recommended): download the archive linked in the manuscript's Data
  and Code Availability statement (DOI to be added on acceptance).
- Option B: regenerate on a GPU:

```bash
python data_preparation/extract_latents.py --tsbadu
```

## 2. Synthetic controlled streams

The streams themselves regenerate deterministically on CPU in minutes:

```bash
python exp2_adaptation_retention/scripts/make_synthetic.py
# writes data/synthetic/{v2,v4b,v6,v7}/*.npz (values + labels)
```

**Cached latents for synthetic suites** (`v2_latents`, `v4b_latents`) are needed
by the memory replays (Figure 3), trajectory reconstruction (Figure 4), and the
verification experiments:

```bash
python data_preparation/extract_latents.py --suite synthetic/v2
python data_preparation/extract_latents.py --suite synthetic/v4b
```

or download them from the same archive as the benchmark cache.

## 2b. Verification-expansion streams (Experiment 5)

The 540-stream suite (~11 GB with caches) is not archived; regenerate it and
run the pipeline with:

```bash
python exp5_verification_expansion/scripts/generate_streams.py
python exp5_verification_expansion/scripts/run_experiments.py
```

Aggregate results are shipped (`STREAM_LEVEL_RESULTS.csv`,
`PAIRED_COMPARISON.csv`, `STATISTICAL_SUMMARY.csv`, `FIGURE_DATA/`).

## 3. Layout expected by the scripts

```
data/
├── raw/TSB-AD-U/*.csv            # labels + values (option: env ADRD_TSBAD_RAW)
├── tsbadu_latents/*.npz          # 350 files: lat, starts
└── synthetic/
    ├── v2/  v2_latents/          # Anomaly Duration and Drift suite + MOMENT cache
    ├── v4b/ v4b_latents/         # Prolonged Anomalies suite + MOMENT cache
    ├── v6/                       # Anomaly Duration and Memory Capacity suite (raw windows; no latents needed)
    └── v7/                       # Benign Distribution Shifts suite (raw/statistical features only)
```

Redirect the whole tree with `ADRD_DATA=/path/to/data`.

## 4. Third-party code

`third_party/TSB-AD` is the official benchmark toolkit (Apache-2.0, see its
own LICENSE). It is used for the official VUS-PR metric implementation and the
evaluation file list; it is not modified.
