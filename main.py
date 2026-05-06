from __future__ import annotations

import pandas as pd

from src.evaluate import build_metrics_table, select_best_model
from src.forecasting import plot_global_comparison, run_state_forecasting
from src.preprocessing import load_dataset, preprocess_data, split_state_data
from src.utils import ensure_dirs, log


DATA_PATH = "data/Forecasting Case- Study.xlsx"
FORECAST_PATH = "outputs/forecasts/final_forecasts.csv"
METRICS_PATH = "outputs/metrics/model_comparison.csv"
BEST_MODELS_PATH = "outputs/metrics/best_models_by_state.csv"


def main() -> None:
    ensure_dirs(
        [
            "outputs/forecasts",
            "outputs/metrics",
            "outputs/plots",
            "models",
        ]
    )

    log("Loading dataset...")
    raw_df = load_dataset(DATA_PATH)
    clean_df = preprocess_data(raw_df)
    log(f"Prepared dataset shape: {clean_df.shape}")

    all_metrics = []
    all_forecasts = []
    processed_states = 0

    for state, state_df in clean_df.groupby("state", sort=True):
        try:
            state_df = state_df.sort_values("date").reset_index(drop=True)
            split = split_state_data(state_df, horizon=8)
            output = run_state_forecasting(
                state=state,
                train_df=split["train"],
                test_df=split["test"],
                model_dir="models",
                plot_dir="outputs/plots",
                horizon=8,
            )
            if output is None:
                continue
            all_metrics.extend(output.metric_rows)
            all_forecasts.extend(output.forecast_rows)
            processed_states += 1
            log(f"Completed forecasting for state: {state}")
        except Exception as ex:
            log(f"Skipping state '{state}' due to error: {ex}")

    metrics_df = build_metrics_table(all_metrics)
    forecasts_df = pd.DataFrame(all_forecasts)
    best_df = select_best_model(metrics_df)

    metrics_df.to_csv(METRICS_PATH, index=False)
    forecasts_df.to_csv(FORECAST_PATH, index=False)
    best_df.to_csv(BEST_MODELS_PATH, index=False)
    plot_global_comparison(metrics_df, "outputs/plots")

    log("Pipeline complete.")
    log(f"Processed states: {processed_states}")
    log(f"Saved metrics: {METRICS_PATH}")
    log(f"Saved forecasts: {FORECAST_PATH}")
    log(f"Saved best models: {BEST_MODELS_PATH}")

    if not best_df.empty:
        print("\nBest model per state (lowest RMSE):")
        print(best_df.to_string(index=False))


if __name__ == "__main__":
    main()

