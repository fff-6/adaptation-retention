"""TSB-AD-U 数据装载与官方指标（复用 TheDatumOrg/TSB-AD 实现，不重写 VUS）。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_PROJECT = Path(__file__).resolve().parents[2]
_THIRD = _PROJECT / "third_party" / "TSB-AD"
if str(_THIRD) not in sys.path:
    sys.path.insert(0, str(_THIRD))

from TSB_AD.evaluation.metrics import get_metrics  # noqa: E402
from TSB_AD.model_wrapper import run_MatrixProfile  # noqa: E402

# 数据目录：默认 E 盘缓存（论文完成后整体删除），可用环境变量覆盖
DATA_DIR = Path(os.environ.get("DRIFTGATE_DATA_DIR", Path(__file__).resolve().parents[2] / "data" / "raw" / "TSB-AD-U"))
FILE_LIST = _THIRD / "Datasets" / "File_List" / "TSB-AD-U-Eva.csv"  # 官方 350 条评测清单


def official_eval_files() -> list[str]:
    """官方 350 条评测文件名（与排行榜 uni_mergedTable 一致）。"""
    return pd.read_csv(FILE_LIST)["file_name"].tolist()

# 排行榜锚点（uni_mergedTable_VUS-PR.csv，官方仓库）
LEADERBOARD_VUS_PR = {
    "001_NAB_id_1_Facility_tr_1007_1st_2014.csv": {
        "MatrixProfile": 0.0939662130617208,
        "MOMENT (ZS)": 0.5724368938575730,
        "Chronos": 0.1476664075454670,
    }
}


def _find_file(name: str) -> Path:
    for p in DATA_DIR.rglob(name):
        return p
    for p in DATA_DIR.rglob(f"*{name}*"):
        return p
    raise FileNotFoundError(f"dataset file not found: {name}")


def load_univariate(name: str) -> tuple[np.ndarray, np.ndarray]:
    """返回 (values 1D float, labels 0/1 int)。自动识别 value/label 列。"""
    path = _find_file(name)
    df = pd.read_csv(path)
    cols = [c.lower() for c in df.columns]
    if "value" in cols:
        vcol = df.columns[cols.index("value")]
    else:
        vcol = df.columns[-2] if len(df.columns) >= 2 else df.columns[0]
    if "label" in cols:
        lcol = df.columns[cols.index("label")]
    else:
        lcol = df.columns[-1]
    values = df[vcol].to_numpy(dtype=float)
    labels = df[lcol].to_numpy(dtype=int)
    return values, labels


def compute_metrics(score: np.ndarray, labels: np.ndarray, sliding_window: int = 100) -> dict:
    """官方 get_metrics 包装。score/labels 长度需一致。"""
    score = np.asarray(score, dtype=float).ravel()
    labels = np.asarray(labels, dtype=int).ravel()
    assert len(score) == len(labels), f"length mismatch: {len(score)} vs {len(labels)}"
    return get_metrics(score, labels, slidingWindow=sliding_window)


def matrixprofile_score(values: np.ndarray, periodicity: int = 1) -> np.ndarray:
    """官方 run_MatrixProfile（确定性）。窗口=主导周期(rank=periodicity)。"""
    return run_MatrixProfile(values.reshape(-1, 1), periodicity=periodicity, n_jobs=1).ravel()
