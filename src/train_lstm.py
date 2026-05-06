from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

try:
    from tensorflow.keras.layers import LSTM, Dense
    from tensorflow.keras.models import Sequential
except Exception:  # pragma: no cover
    Sequential = None
    LSTM = None
    Dense = None


@dataclass
class LstmResult:
    model_name: str
    predictions: np.ndarray
    future_forecast: np.ndarray
    fitted_model: object
    scaler: MinMaxScaler
    sequence_length: int


def _create_sequences(values: np.ndarray, seq_len: int):
    X, y = [], []
    for i in range(seq_len, len(values)):
        X.append(values[i - seq_len : i])
        y.append(values[i])
    return np.array(X), np.array(y)


def train_lstm_model(
    train_df: pd.DataFrame, test_df: pd.DataFrame, horizon: int = 8
) -> Optional[LstmResult]:
    if Sequential is None:
        return None

    train_vals = train_df["total"].values.reshape(-1, 1).astype("float32")
    scaler = MinMaxScaler()
    scaled_train = scaler.fit_transform(train_vals)

    seq_len = min(12, max(4, len(scaled_train) // 4))
    X_train, y_train = _create_sequences(scaled_train, seq_len)
    if len(X_train) < 8:
        return None

    model = Sequential(
        [
            LSTM(32, activation="tanh", input_shape=(seq_len, 1)),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    model.fit(X_train, y_train, epochs=40, batch_size=8, verbose=0)

    history_scaled = scaled_train.flatten().tolist()
    val_preds_scaled = []
    for _ in range(len(test_df)):
        x = np.array(history_scaled[-seq_len:]).reshape(1, seq_len, 1)
        pred = float(model.predict(x, verbose=0)[0][0])
        val_preds_scaled.append(pred)
        history_scaled.append(pred)
    val_preds = scaler.inverse_transform(np.array(val_preds_scaled).reshape(-1, 1)).flatten()

    all_vals = pd.concat([train_df["total"], test_df["total"]], ignore_index=True).values
    all_scaled = scaler.fit_transform(all_vals.reshape(-1, 1)).flatten().tolist()
    future_scaled = []
    for _ in range(horizon):
        x = np.array(all_scaled[-seq_len:]).reshape(1, seq_len, 1)
        pred = float(model.predict(x, verbose=0)[0][0])
        future_scaled.append(pred)
        all_scaled.append(pred)
    future_preds = scaler.inverse_transform(np.array(future_scaled).reshape(-1, 1)).flatten()

    return LstmResult(
        model_name="LSTM",
        predictions=np.maximum(val_preds, 0),
        future_forecast=np.maximum(future_preds, 0),
        fitted_model=model,
        scaler=scaler,
        sequence_length=seq_len,
    )

