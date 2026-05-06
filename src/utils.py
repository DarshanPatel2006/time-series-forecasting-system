from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import pandas as pd


def ensure_dirs(paths: Iterable[str]) -> None:
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.where(y_true == 0, 1e-8, y_true)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100)


def save_json(data: Dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def log(message: str) -> None:
    print(f"[INFO] {message}")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    renamed = {col: col.strip().lower().replace(" ", "_") for col in df.columns}
    return df.rename(columns=renamed)

