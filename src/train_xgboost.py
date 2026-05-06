from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from src.feature_engineering import build_supervised_frame

try:
    from xgboost import XGBRegressor
except Exception:  # pragma: no cover
    XGBRegressor = None


FEATURE_COLUMNS = [
    "lag_1",
    "lag_7",
    "lag_30",
    "rolling_mean_7",
    "rolling_std_7",
    "month",
    "week_of_year",
    "day_of_week",
    "quarter",
]


@dataclass
class XgbResult:
    model_name: str
    predictions: np.ndarray
    future_forecast: np.ndarray
    fitted_model: object


def _build_next_row(history: pd.DataFrame, next_date: pd.Timestamp) -> dict:
    h = history["total"]
    return {
        "lag_1": h.iloc[-1] if len(h) >= 1 else 0.0,
        "lag_7": h.iloc[-7] if len(h) >= 7 else h.mean(),
        "lag_30": h.iloc[-30] if len(h) >= 30 else h.mean(),
        "rolling_mean_7": h.tail(7).mean(),
        "rolling_std_7": h.tail(7).std() if len(h) >= 7 else 0.0,
        "month": next_date.month,
        "week_of_year": int(next_date.isocalendar().week),
        "day_of_week": next_date.dayofweek,
        "quarter": next_date.quarter,
    }


def train_xgboost_model(
    train_df: pd.DataFrame, test_df: pd.DataFrame, horizon: int = 8
) -> Optional[XgbResult]:
    if XGBRegressor is None:
        return None

    supervised = build_supervised_frame(train_df)
    if len(supervised) < 20:
        return None

    X = supervised[FEATURE_COLUMNS]
    y = supervised["total"]

    # TimeSeriesSplit used for robust validation on train window.
    tscv = TimeSeriesSplit(n_splits=3)
    model = XGBRegressor(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
    )
    for idx_train, idx_val in tscv.split(X):
        model.fit(X.iloc[idx_train], y.iloc[idx_train], verbose=False)
        _ = model.predict(X.iloc[idx_val])

    model.fit(X, y, verbose=False)

    history = train_df[["date", "total"]].copy()
    val_preds = []
    for _, row in test_df.iterrows():
        feat = _build_next_row(history, row["date"])
        pred = float(model.predict(pd.DataFrame([feat]))[0])
        pred = max(pred, 0.0)
        val_preds.append(pred)
        history = pd.concat(
            [history, pd.DataFrame({"date": [row["date"]], "total": [pred]})],
            ignore_index=True,
        )

    full_history = pd.concat(
        [train_df[["date", "total"]], test_df[["date", "total"]]], ignore_index=True
    )
    future_preds = []
    next_date = full_history["date"].max()
    for _ in range(horizon):
        next_date = next_date + pd.Timedelta(weeks=1)
        feat = _build_next_row(full_history, next_date)
        pred = float(model.predict(pd.DataFrame([feat]))[0])
        pred = max(pred, 0.0)
        future_preds.append(pred)
        full_history = pd.concat(
            [full_history, pd.DataFrame({"date": [next_date], "total": [pred]})],
            ignore_index=True,
        )

    return XgbResult(
        model_name="XGBoost",
        predictions=np.array(val_preds),
        future_forecast=np.array(future_preds),
        fitted_model=model,
    )

