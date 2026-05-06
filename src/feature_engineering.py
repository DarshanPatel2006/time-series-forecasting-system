from __future__ import annotations

import pandas as pd


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["month"] = out["date"].dt.month
    out["day_of_week"] = out["date"].dt.dayofweek
    out["quarter"] = out["date"].dt.quarter
    out["week_of_year"] = out["date"].dt.isocalendar().week.astype(int)
    return out


def add_lag_and_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().sort_values("date")
    out["lag_1"] = out["total"].shift(1)
    out["lag_7"] = out["total"].shift(7)
    out["lag_30"] = out["total"].shift(30)
    out["rolling_mean_7"] = out["total"].rolling(window=7).mean().shift(1)
    out["rolling_std_7"] = out["total"].rolling(window=7).std().shift(1)
    out["rolling_std_7"] = out["rolling_std_7"].fillna(0)
    out = add_time_features(out)
    return out


def build_supervised_frame(df: pd.DataFrame) -> pd.DataFrame:
    features_df = add_lag_and_rolling_features(df)
    return features_df.dropna().reset_index(drop=True)

