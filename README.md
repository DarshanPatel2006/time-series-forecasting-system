# End-to-End Time Series Forecasting Project

This project builds a production-style, beginner-friendly forecasting pipeline to predict the **next 8 weeks of sales for each state** from an Excel dataset.

## 1) Project Overview

The system:
- loads and cleans raw data from Excel
- prepares weekly time series for each state
- trains 4 model families (ARIMA/SARIMA, Prophet, XGBoost, LSTM)
- evaluates models using MAE, RMSE, MAPE
- automatically picks the best model per state (lowest RMSE)
- generates 8-week forecasts
- saves forecasts, metrics, and plots
- optionally serves forecasts via a simple Flask API

## 2) Dataset Description

Expected input file: `data/Forecasting Case- Study.xlsx`

Expected columns:
- `State`
- `Date`
- `Total`
- `Category` (optional in modeling flow)

## 3) Technologies Used

- Python
- pandas, numpy
- matplotlib, seaborn
- scikit-learn
- statsmodels (ARIMA/SARIMA)
- prophet
- xgboost
- tensorflow/keras (LSTM)
- flask (optional API)

## 4) Folder Structure

```bash
forecasting-project/
│
├── data/
│   └── Forecasting Case- Study.xlsx
│
├── notebooks/
│   └── exploration.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train_arima.py
│   ├── train_prophet.py
│   ├── train_xgboost.py
│   ├── train_lstm.py
│   ├── evaluate.py
│   ├── forecasting.py
│   └── utils.py
│
├── outputs/
│   ├── forecasts/
│   │   └── final_forecasts.csv
│   ├── plots/
│   └── metrics/
│       ├── model_comparison.csv
│       └── best_models_by_state.csv
│
├── models/
├── app.py
├── requirements.txt
├── README.md
└── main.py
```

## 5) Installation Steps

1. Create virtual environment (recommended):
   - Windows: `python -m venv .venv && .venv\Scripts\activate`
2. Install dependencies:
   - `pip install -r requirements.txt`
3. Place the dataset at:
   - `data/Forecasting Case- Study.xlsx`

## 6) How to Run

Run full pipeline:

```bash
python main.py
```

Optional Flask API:

```bash
python app.py
```

API endpoint example:

```bash
GET /predict/<state>
```

## 7) Models Used

### ARIMA / SARIMA
- Tests multiple ARIMA/SARIMA candidates
- Selects best by AIC

### Prophet
- Uses `ds`/`y` schema
- Captures trend + seasonality

### XGBoost
- Uses lag, rolling, and calendar features:
  - `lag_1`, `lag_7`, `lag_30`
  - `rolling_mean_7`, `rolling_std_7`
  - `month`, `week_of_year`, `day_of_week`, `quarter`
- Uses `TimeSeriesSplit` for robust time-based validation

### LSTM
- Lightweight single-layer LSTM
- MinMax scaling + sequence modeling
- Recursive multi-step forecasting

## 8) Results and Outputs

After execution:
- forecasts: `outputs/forecasts/final_forecasts.csv`
- model metrics: `outputs/metrics/model_comparison.csv`
- best model per state: `outputs/metrics/best_models_by_state.csv`
- charts: `outputs/plots/`

## 9) Forecasting Example

`final_forecasts.csv` includes:
- `State`
- `Date`
- `Forecast`
- `Best_Model`

## 10) Future Improvements

- add holiday/event feature flags
- tune ARIMA/SARIMA seasonal periods more deeply
- hyperparameter optimization for XGBoost/LSTM
- model registry and experiment tracking
- production deployment with Docker + CI/CD

