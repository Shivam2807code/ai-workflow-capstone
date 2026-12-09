import os
import time
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error

MODEL_DIR = "models"
LOG_DIR = "logs"


def engineer_features(df):
    """Creates lag and rolling window features for time-series revenue forecasting."""
    df = df.sort_values("date").copy()
    df["target_30d"] = df["revenue"].rolling(window=30, min_periods=1).sum().shift(-30)
    df["lag_7d"] = df["revenue"].rolling(window=7, min_periods=1).sum()
    df["lag_14d"] = df["revenue"].rolling(window=14, min_periods=1).sum()
    df["lag_30d"] = df["revenue"].rolling(window=30, min_periods=1).sum()
    return df.dropna()


def train_and_select_model(
    data_path="data/clean_revenue.csv", model_dir=MODEL_DIR, log_dir=LOG_DIR
):
    """Trains multiple models, selects the best based on RMSE, saves artifact, and logs metrics."""
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    df = pd.read_csv(data_path)
    df["date"] = pd.to_datetime(df["date"])

    featured = engineer_features(df)
    X = pd.get_dummies(
        featured[["country", "lag_7d", "lag_14d", "lag_30d", "views"]],
        drop_first=True,
    )
    y = featured["target_30d"]

    split = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    candidates = {
        "baseline_ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "gradient_boosting": GradientBoostingRegressor(random_state=42),
    }

    best_name, best_model, best_rmse = None, None, float("inf")
    results = {}

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        results[name] = rmse
        if rmse < best_rmse:
            best_name, best_model, best_rmse = name, model, rmse

    artifact = {
        "model": best_model,
        "features": list(X.columns),
        "model_name": best_name,
        "rmse": best_rmse,
    }
    joblib.dump(artifact, os.path.join(model_dir, "prod_model.joblib"))

    log_entry = {
        "event": "train",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "selected_model": best_name,
        "rmse_comparison": results,
    }
    with open(os.path.join(log_dir, "train.log"), "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry) + "\n")

    return artifact


def predict_revenue(
    country="all",
    lag_7d=1000.0,
    lag_14d=2000.0,
    lag_30d=4500.0,
    views=500,
    model_dir=MODEL_DIR,
    log_dir=LOG_DIR,
):
    """Generates predictions for a specific country or all countries combined and logs latency/drift metrics."""
    start_time = time.time()
    os.makedirs(log_dir, exist_ok=True)

    artifact_path = os.path.join(model_dir, "prod_model.joblib")
    artifact = joblib.load(artifact_path)
    model = artifact["model"]
    feature_cols = artifact["features"]

    row = {col: 0 for col in feature_cols}
    row["lag_7d"] = lag_7d
    row["lag_14d"] = lag_14d
    row["lag_30d"] = lag_30d
    row["views"] = views

    if country.lower() != "all":
        country_col = f"country_{country}"
        if country_col in row:
            row[country_col] = 1

    X_pred = pd.DataFrame([row])[feature_cols]
    prediction = float(model.predict(X_pred)[0])
    runtime = round(time.time() - start_time, 4)

    log_entry = {
        "event": "predict",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "country": country,
        "prediction": prediction,
        "input_lag_30d": lag_30d,
        "runtime_sec": runtime,
    }
    with open(os.path.join(log_dir, "predict.log"), "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry) + "\n")

    return {
        "country": country,
        "predicted_30d_revenue": round(prediction, 2),
        "runtime_sec": runtime,
    }
