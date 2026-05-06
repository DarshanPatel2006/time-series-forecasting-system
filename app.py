from __future__ import annotations

import pandas as pd
from flask import Flask, jsonify

FORECAST_PATH = "outputs/forecasts/final_forecasts.csv"

app = Flask(__name__)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict/<state>", methods=["GET"])
def predict(state: str):
    try:
        df = pd.read_csv(FORECAST_PATH)
    except FileNotFoundError:
        return jsonify({"error": "Forecast file not found. Run main.py first."}), 404

    state_df = df[df["State"].str.lower() == state.lower()]
    if state_df.empty:
        return jsonify({"error": f"No forecast found for state '{state}'."}), 404

    response = {
        "state": state_df["State"].iloc[0],
        "best_model": state_df["Best_Model"].iloc[0],
        "forecast": state_df["Forecast"].round(2).tolist(),
        "dates": state_df["Date"].tolist(),
    }
    return jsonify(response)


if __name__ == "__main__":
    app.run(debug=True)

