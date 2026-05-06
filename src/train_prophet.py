from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

try:
    from prophet import Prophet
except Exception:  # pragma: no cover
    Prophet = None


@dataclass
class ProphetResult:
    model_name: str
    predictions: np.ndarray
    future_forecast: np.ndarray
    fitted_model: object


def train_prophet_model(
    train_df: pd.DataFrame, test_df: pd.DataFrame, horizon: int = 8
) -> Optional[ProphetResult]:
    if Prophet is None:
        return None

    tr = train_df.rename(columns={"date": "ds", "total": "y"})[["ds", "y"]]
    ts = test_df.rename(columns={"date": "ds", "total": "y"})[["ds", "y"]]

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
    )
    model.fit(tr)

    val_dates = ts[["ds"]].copy()
    val_fc = model.predict(val_dates)["yhat"].values

    all_df = pd.concat([tr, ts], ignore_index=True)
    final_model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
    )
    final_model.fit(all_df)
    future_df = final_model.make_future_dataframe(periods=horizon, freq="W")
    future_fc = final_model.predict(future_df)["yhat"].tail(horizon).values

    return ProphetResult(
        model_name="Prophet",
        predictions=np.maximum(val_fc, 0),
        future_forecast=np.maximum(future_fc, 0),
        fitted_model=final_model,
    )

