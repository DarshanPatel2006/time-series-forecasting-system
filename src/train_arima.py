from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX


@dataclass
class ArimaResult:
    model_name: str
    predictions: np.ndarray
    future_forecast: np.ndarray
    fitted_model: object


def _fit_candidate(series: pd.Series, order, seasonal_order):
    model = SARIMAX(
        series,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    return model.fit(disp=False)


def train_arima_sarima(
    train_df: pd.DataFrame, test_df: pd.DataFrame, horizon: int = 8
) -> Optional[ArimaResult]:
    y_train = train_df["total"].astype(float)
    y_test = test_df["total"].astype(float)
    best_aic = float("inf")
    best_fit = None
    best_name = "ARIMA"

    candidates = [
        ((1, 1, 1), (0, 0, 0, 0), "ARIMA"),
        ((2, 1, 1), (0, 0, 0, 0), "ARIMA"),
        ((1, 1, 1), (1, 1, 1, 4), "SARIMA"),
        ((1, 1, 1), (1, 1, 1, 12), "SARIMA"),
    ]

    for order, seasonal, name in candidates:
        try:
            fit = _fit_candidate(y_train, order, seasonal)
            if fit.aic < best_aic:
                best_aic = fit.aic
                best_fit = fit
                best_name = name
        except Exception:
            continue

    if best_fit is None:
        return None

    pred = best_fit.get_forecast(steps=len(y_test)).predicted_mean.values
    final_fit = _fit_candidate(
        pd.concat([y_train, y_test], ignore_index=True),
        best_fit.model.order,
        best_fit.model.seasonal_order,
    )
    future = final_fit.get_forecast(steps=horizon).predicted_mean.values

    return ArimaResult(
        model_name=best_name,
        predictions=np.maximum(pred, 0),
        future_forecast=np.maximum(future, 0),
        fitted_model=final_fit,
    )

