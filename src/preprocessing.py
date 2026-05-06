from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd

from src.utils import normalize_columns


def load_dataset(path: str) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Please place the Excel file in data/."
        )
    df = pd.read_excel(path, engine="openpyxl")
    df = normalize_columns(df)
    return df


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    required_cols = {"state", "date", "total"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    clean_df = df.copy()
    clean_df["date"] = pd.to_datetime(clean_df["date"], errors="coerce")
    clean_df["total"] = pd.to_numeric(clean_df["total"], errors="coerce")

    clean_df = clean_df.dropna(subset=["state", "date"])
    clean_df["total"] = clean_df["total"].fillna(0)
    clean_df["state"] = clean_df["state"].astype(str).str.strip()

    clean_df = clean_df.drop_duplicates()
    clean_df = clean_df.sort_values(["state", "date"])

    # Aggregate into weekly sales by state for 8-week forecasting.
    weekly_frames = []
    for state, state_df in clean_df.groupby("state", sort=True):
        indexed = state_df.set_index("date").sort_index()
        weekly = indexed["total"].resample("W").sum().to_frame("total")
        full_idx = pd.date_range(weekly.index.min(), weekly.index.max(), freq="W")
        weekly = weekly.reindex(full_idx)
        weekly["total"] = weekly["total"].fillna(0.0)
        weekly = weekly.reset_index().rename(columns={"index": "date"})
        weekly["state"] = state
        weekly_frames.append(weekly)

    output = pd.concat(weekly_frames, ignore_index=True)
    output = output[["state", "date", "total"]].sort_values(["state", "date"])
    return output


def split_state_data(state_df: pd.DataFrame, horizon: int = 8) -> Dict[str, pd.DataFrame]:
    if len(state_df) <= horizon + 10:
        raise ValueError(
            f"Not enough history for state '{state_df['state'].iloc[0]}' to split train/test."
        )
    train_df = state_df.iloc[:-horizon].copy()
    test_df = state_df.iloc[-horizon:].copy()
    return {"train": train_df, "test": test_df}

