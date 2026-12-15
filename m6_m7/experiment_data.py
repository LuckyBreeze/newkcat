"""Paths for precomputed inputs. Environment variables are read at import time."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DATA_ROOT = Path(os.environ.get("KCAT_DATA_ROOT", "data"))
DEFAULT_OUT = Path("runs")
SHARED = Path(os.environ.get("KCAT_SHARED", DATA_ROOT / "shared_features"))
SPLITS = Path(os.environ.get("KCAT_SPLITS", DATA_ROOT / "datasets"))
CHEM_SPLITS = Path(os.environ.get("KCAT_CHEM_SPLITS", SPLITS))
ALL_SCENARIOS = ("cluster40", "cluster60", "cluster80", "cluster90", "random", "BM", "Tanimoto04")


def scenario_dataset_dir(scenario: str) -> Path:
    if scenario not in ALL_SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario}")
    root = CHEM_SPLITS if scenario in ("BM", "Tanimoto04") else SPLITS
    return root / scenario


def load_scenario_train_valid_test_7scenes(
    scenario: str,
) -> tuple[
    list[dict[str, Any]], np.ndarray, np.ndarray,
    list[dict[str, Any]], np.ndarray, np.ndarray,
    list[dict[str, Any]], np.ndarray, np.ndarray,
]:
    """Load official train.csv, valid.csv, and test.csv mapped to shared_features/catapro.npy [32980, 1959]."""
    shared_dir = SHARED
    rows_meta = json.loads((shared_dir / "rows.json").read_text(encoding="utf-8"))
    mat = np.load(shared_dir / "catapro.npy", allow_pickle=False, mmap_mode="r")
    uid_to_idx = {str(r["row_uid"]): idx for idx, r in enumerate(rows_meta)}

    if len(uid_to_idx) != len(rows_meta) or mat.shape != (len(rows_meta), 1959):
        raise ValueError("Expected unique metadata IDs and an aligned N x 1959 feature matrix")
    sdir = scenario_dataset_dir(scenario)
    tr_df = pd.read_csv(sdir / "train.csv", dtype={"row_uid": str})
    va_df = pd.read_csv(sdir / "valid.csv", dtype={"row_uid": str})
    te_df = pd.read_csv(sdir / "test.csv", dtype={"row_uid": str})

    ids = pd.concat([frame["row_uid"] for frame in (tr_df, va_df, te_df)], ignore_index=True)
    if ids.isna().any() or ids.astype(str).duplicated().any():
        raise ValueError("Expected unique row_uid values across the three split files")
    if scenario != "random":
        for frame in (tr_df, va_df, te_df):
            if frame["cluster_id"].isna().any():
                raise ValueError("Missing cluster_id")
    def extract(df: pd.DataFrame):
        recs = df.to_dict("records")
        idxs, y = [], []
        for r in recs:
            uid = str(r["row_uid"])
            idx = uid_to_idx[uid]
            lbl = float(r["log10kcat_max"])
            if not np.isclose(float(rows_meta[idx]["label"]), lbl, atol=1e-5, rtol=0):
                raise RuntimeError(f"Label mismatch for {uid}")
            r["origin_record_id"] = uid
            idxs.append(idx)
            y.append(lbl)
        x = np.asarray(mat[np.asarray(idxs, dtype=np.int64)], dtype=np.float32)
        return recs, x, np.asarray(y, dtype=np.float64)

    tr_rows, tr_x, tr_y = extract(tr_df)
    va_rows, va_x, va_y = extract(va_df)
    te_rows, te_x, te_y = extract(te_df)
    return tr_rows, tr_x, tr_y, va_rows, va_x, va_y, te_rows, te_x, te_y
