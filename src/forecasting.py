from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.evaluate import calculate_metrics
from src.train_arima import train_arima_sarima
from src.train_lstm import train_lstm_model
from src.train_prophet import train_prophet_model
from src.train_xgboost import train_xgboost_model
from src.utils import log


@dataclass
class StateForecastOutput:
    metric_rows: List[Dict]
    best_model_row: Dict
    forecast_rows: List[Dict]


def _plot_state_forecast(
    state: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    forecast_dates: pd.Series,
    future_forecast,
    output_dir: str,
) -> None:
    plt.figure(figsize=(11, 5))
    plt.plot(train_df["date"], train_df["total"], label="Train", linewidth=2)
    plt.plot(test_df["date"], test_df["total"], label="Actual (last 8 weeks)", linewidth=2)
    plt.plot(forecast_dates, future_forecast, label="Future forecast (8 weeks)", linestyle="--")
    plt.title(f"{state} - Historical and Forecasted Sales")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{output_dir}/{state}_forecast.png")
    plt.close()


def run_state_forecasting(
    state: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    model_dir: str,
    plot_dir: str,
    horizon: int = 8,
) -> Optional[StateForecastOutput]:
    model_runs = []
    metric_rows: List[Dict] = []

    model_runs.append(train_arima_sarima(train_df, test_df, horizon=horizon))
    model_runs.append(train_prophet_model(train_df, test_df, horizon=horizon))
    model_runs.append(train_xgboost_model(train_df, test_df, horizon=horizon))
    model_runs.append(train_lstm_model(train_df, test_df, horizon=horizon))
    model_runs = [m for m in model_runs if m is not None]

    if not model_runs:
        log(f"Skipping state '{state}' because no model trained.")
        return None

    y_true = test_df["total"].values
    for result in model_runs:
        scores = calculate_metrics(y_true, result.predictions)
        metric_rows.append(
            {
                "State": state,
                "Model": result.model_name,
                "MAE": scores["MAE"],
                "RMSE": scores["RMSE"],
                "MAPE": scores["MAPE"],
            }
        )

    state_metrics = pd.DataFrame(metric_rows).sort_values("RMSE")
    best_row = state_metrics.iloc[0].to_dict()
    best_model_name = best_row["Model"]
    best_result = next(item for item in model_runs if item.model_name == best_model_name)

    model_path = f"{model_dir}/{state}_{best_model_name}.joblib"
    if best_model_name != "LSTM":
        joblib.dump(best_result.fitted_model, model_path)

    future_dates = pd.date_range(test_df["date"].max() + pd.Timedelta(weeks=1), periods=horizon, freq="W")
    _plot_state_forecast(
        state=state,
        train_df=train_df,
        test_df=test_df,
        forecast_dates=future_dates,
        future_forecast=best_result.future_forecast,
        output_dir=plot_dir,
    )

    forecast_rows = []
    for dt, value in zip(future_dates, best_result.future_forecast):
        forecast_rows.append(
            {
                "State": state,
                "Date": dt.date(),
                "Forecast": float(value),
                "Best_Model": best_model_name,
            }
        )
    return StateForecastOutput(
        metric_rows=metric_rows,
        best_model_row=best_row,
        forecast_rows=forecast_rows,
    )


def plot_global_comparison(metrics_df: pd.DataFrame, output_dir: str) -> None:
    if metrics_df.empty:
        return
    plt.figure(figsize=(12, 6))
    sns.barplot(data=metrics_df, x="State", y="RMSE", hue="Model")
    plt.title("State-wise Model RMSE Comparison")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/model_comparison_rmse.png")
    plt.close()

