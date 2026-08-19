# PURPOSE

# This module builds a deep learning LSTM model for oil production forecasting.

# It is designed for:

# Time-series forecasting per well
# Capturing long-term reservoir behavior
# Modeling decline curves with memory effects
# Improving prediction over tree-based models
# WHAT IT DOES
# Deep Learning Pipeline
# Sequence generation (sliding window)
# LSTM model training
# Forecast next production values
# Save predictions for comparison
# INPUT
# data/processed/ml_features.parquet
# OUTPUTS
# data/models/lstm_model.h5
# data/predictions/lstm_predictions.csv
# ml/output/lstm_predictions.csv (dashboard CSV-fallback copy — see note below)

# ==========================================================
# FILE: ml/lstm_forecast.py
# ==========================================================

import pandas as pd
import numpy as np
from pathlib import Path
import logging

from sklearn.preprocessing import MinMaxScaler

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "ml_features.parquet"

MODEL_DIR = PROJECT_ROOT / "data" / "models"
PRED_DIR = PROJECT_ROOT / "data" / "predictions"
DASHBOARD_OUTPUT_DIR = PROJECT_ROOT / "ml" / "output"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
PRED_DIR.mkdir(parents=True, exist_ok=True)
DASHBOARD_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = MODEL_DIR / "lstm_model.h5"
PRED_FILE = PRED_DIR / "lstm_predictions.csv"
# dashboard/data_access.py's load_forecast() CSV fallback reads from HERE,
# not from PRED_FILE above — those are two different paths that used to
# silently never meet (the dashboard would show "no forecast yet" even
# after a successful run). Every run now appends this well's forecast here
# too, in the well_id/forecast_date/model_name/predicted_oil schema the
# dashboard expects.
DASHBOARD_PRED_FILE = DASHBOARD_OUTPUT_DIR / "lstm_predictions.csv"

# ==========================================================
# LOGGING
# ==========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("LSTM_MODEL")

# ==========================================================
# LOAD DATA
# ==========================================================

def load_data():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Missing file: {INPUT_FILE}")

    df = pd.read_parquet(INPUT_FILE)

    df = df.sort_values(["well_id", "report_date"])

    logger.info(f"Loaded dataset: {df.shape}")

    return df

# ==========================================================
# PREPARE SEQUENCES
# ==========================================================

def create_sequences(data, target_col, window_size=10):

    X, y = [], []

    for i in range(len(data) - window_size):

        X.append(data[i:i + window_size])
        y.append(data[i + window_size])

    return np.array(X), np.array(y)

# ==========================================================
# MODEL BUILDING
# ==========================================================

def build_model(input_shape):

    model = Sequential()

    model.add(LSTM(64, return_sequences=True, input_shape=input_shape))
    model.add(LSTM(32))
    model.add(Dense(1))

    model.compile(
        optimizer="adam",
        loss="mse"
    )

    return model

# ==========================================================
# TRAIN (PER WELL)
# ==========================================================
# A previous version trained on df[features] straight off load_data() —
# ALL wells concatenated in one sequence, sorted by well_id then date. With
# 7 real wells of very different scale and history length, that means each
# well-boundary crossing is an artificial jump the model has no way to
# know is a boundary, not real dynamics — actively harmful for a real
# multi-well dataset (harmless-looking on the old single-well synthetic
# data, which is presumably why it went unnoticed). train_lstm() now
# expects to be called with one well's data already filtered — see
# run_lstm_forecast() below, which does the filtering.

def train_lstm(df, validation_split: float = 0.0):

    features = ["oil_bpd"]

    scaler = MinMaxScaler()

    df_scaled = scaler.fit_transform(df[features])

    window_size = 10

    X, y = create_sequences(df_scaled, "oil_bpd", window_size)

    X = X.reshape((X.shape[0], X.shape[1], 1))

    model = build_model((X.shape[1], X.shape[2]))

    logger.info("Training LSTM model...")

    # validation_split>0 captures a real train/val loss curve (used by
    # run_lstm_backtest_and_learning_curve() below); the original
    # run_lstm_forecast() production path below still calls this with the
    # default 0.0 — unchanged behavior.
    history = model.fit(
        X,
        y,
        epochs=10,
        batch_size=32,
        verbose=0,
        validation_split=validation_split,
    )

    return model, scaler, history

# ==========================================================
# FORECAST
# ==========================================================

def forecast_n_days(model, scaler, df, n_days=30, window_size=10):

    data = scaler.transform(df[["oil_bpd"]].values)

    # start with last window
    current_window = data[-window_size:].reshape(1, window_size, 1)

    predictions = []

    for _ in range(n_days):

        pred = model.predict(current_window, verbose=0)[0][0]
        predictions.append(pred)

        # shift window
        new_window = np.append(current_window[0][1:], [[pred]], axis=0)
        current_window = new_window.reshape(1, window_size, 1)

    # inverse scale
    predictions = scaler.inverse_transform(
        np.array(predictions).reshape(-1, 1)
    )

    return predictions

# ==========================================================
# MAIN PIPELINE
# ==========================================================

from ml.forecast_writer import write_forecast_to_postgres


def run_lstm_forecast(run_id=None, well_id="15/9-F-12", n_days=90):
    """well_id default is a real Volve producer (15/9-F-12 — one of the two
    longest-running real producers, 2008-2016) — the old default,
    "WELL_001", was a synthetic-only well ID that doesn't exist in the real
    data at all."""

    logger.info("====================================")
    logger.info(f"LSTM FORECASTING STARTED — well {well_id}")
    logger.info("====================================")

    df_all = load_data()

    df = df_all[df_all["well_id"] == well_id].sort_values("report_date")
    if df.empty:
        raise ValueError(f"No rows for well_id={well_id!r} in {INPUT_FILE} — "
                          f"available wells: {sorted(df_all['well_id'].unique())}")

    model, scaler, _history = train_lstm(df)

    preds = forecast_n_days(
        model,
        scaler,
        df,
        n_days=n_days
    )

    # ==========================================================
    # BUILD OUTPUT (AIRFLOW + DB READY FORMAT)
    # ==========================================================

    output = pd.DataFrame({
        "forecast_step": range(1, len(preds) + 1),
        "predicted_oil_bpd": preds.flatten()
    })

    # Save locally
    output.to_csv(PRED_FILE, index=False)
    model.save(MODEL_FILE)

    logger.info("Model saved + predictions generated")
    logger.info(f"Predictions shape: {output.shape}")

    # ==========================================================
    # PUSH TO POSTGRES (+ dashboard CSV fallback)
    # ==========================================================

    # Forecast from the day AFTER this well's real last production date —
    # not from today's real-world date. Volve's real data ends 2016-12-01;
    # basing the forecast on datetime.utcnow() would leave a multi-year gap
    # between the actuals line and the forecast line in the dashboard.
    last_real_date = pd.to_datetime(df["report_date"]).max()
    base_date = (last_real_date + pd.Timedelta(days=1)).date()

    write_forecast_to_postgres(
        df=output,
        model_name="LSTM",
        well_id=well_id,
        run_id=run_id,
        base_date=base_date,
    )

    dash_df = pd.DataFrame({
        "well_id": well_id,
        "forecast_date": [base_date + pd.Timedelta(days=i) for i in range(len(output))],
        "model_name": "LSTM",
        "predicted_oil": output["predicted_oil_bpd"].values,
        "prediction_lower": output["predicted_oil_bpd"].values * 0.9,
        "prediction_upper": output["predicted_oil_bpd"].values * 1.1,
    })
    if DASHBOARD_PRED_FILE.exists():
        existing = pd.read_csv(DASHBOARD_PRED_FILE)
        existing = existing[~((existing["well_id"] == well_id) & (existing["model_name"] == "LSTM"))]
        dash_df = pd.concat([existing, dash_df], ignore_index=True)
    dash_df.to_csv(DASHBOARD_PRED_FILE, index=False)
    logger.info(f"Dashboard CSV fallback updated: {DASHBOARD_PRED_FILE}")

    return output


# ==========================================================
# SIX-MODEL COMPARISON: per-well backtest + learning curve — added for
# the Model Comparison tab. Uses the SAME chronological backtest
# methodology as Arps/ARIMA/CNN/RF/XGBoost (see ml/model_utils.py) so
# LSTM's accuracy numbers are directly comparable to the other 5. Writes
# to a SEPARATE file (lstm_forecast_predictions.csv) from run_lstm_
# forecast()'s output above (lstm_predictions.csv / DASHBOARD_PRED_FILE)
# — that existing file/schema feeds the original "Forecast (LSTM)" tab
# and is left untouched.
# ==========================================================

from ml.model_utils import (
    TEST_DAYS as _TEST_DAYS, N_FORECAST_DAYS as _N_FORECAST_DAYS,
    load_features as _load_features, get_well_history as _get_well_history,
    default_forecast_wells as _default_forecast_wells, chrono_split as _chrono_split,
    compute_metrics as _compute_metrics, make_rows as _make_rows,
    save_predictions as _save_predictions, save_metrics as _save_metrics,
    recursive_seq_forecast as _recursive_seq_forecast,
)

LSTM_CMP_PRED_FILE = "lstm_forecast_predictions.csv"
LSTM_CMP_METRICS_FILE = "lstm_forecast_metrics.csv"
LSTM_CMP_LC_FILE = DASHBOARD_OUTPUT_DIR / "lstm_learning_curve.csv"


def run_lstm_backtest_and_learning_curve(wells: list = None, test_days: int = _TEST_DAYS,
                                          n_forecast_days: int = _N_FORECAST_DAYS,
                                          window_size: int = 10):
    logger.info("====================================")
    logger.info("LSTM BACKTEST + LEARNING CURVE STARTED")
    logger.info("====================================")

    df = _load_features()
    wells = wells or _default_forecast_wells(df)

    all_rows, all_metrics, lc_rows = [], [], []

    for well_id in wells:
        w = _get_well_history(well_id, df)
        if len(w) < 150:
            logger.warning(f"skipping {well_id} — only {len(w)} rows")
            continue

        train, test = _chrono_split(w, test_days)
        if len(train) < window_size + 30 or len(test) < 5:
            logger.warning(f"skipping backtest for {well_id} — not enough data")
            continue

        # ---- backtest: train on train only, capture the loss curve ----
        train_df = train[["oil_bpd"]].reset_index(drop=True)
        model, scaler, history = train_lstm(train_df, validation_split=0.1)
        for epoch, (loss, val_loss) in enumerate(
                zip(history.history["loss"], history.history.get("val_loss", [])), start=1):
            lc_rows.append({"model_name": "LSTM", "well_id": well_id, "epoch": epoch,
                             "loss": loss, "val_loss": val_loss})

        last_window = scaler.transform(
            train["oil_bpd"].values[-window_size:].reshape(-1, 1)).flatten()
        bt_preds = _recursive_seq_forecast(model, scaler, last_window, len(test), window_size)

        metrics = _compute_metrics(test["oil_bpd"].values, bt_preds)
        metrics.update({"well_id": well_id, "model_name": "LSTM"})
        all_metrics.append(metrics)
        all_rows.append(_make_rows(well_id, "LSTM", test["report_date"].values,
                                    bt_preds, is_backtest=True))

        # ---- future forecast: retrain on ALL real data for this well ----
        full_df = w[["oil_bpd"]].reset_index(drop=True)
        fc_model, fc_scaler, _ = train_lstm(full_df)
        fc_last_window = fc_scaler.transform(
            w["oil_bpd"].values[-window_size:].reshape(-1, 1)).flatten()
        fc_preds = _recursive_seq_forecast(fc_model, fc_scaler, fc_last_window,
                                            n_forecast_days, window_size)
        last_date = w["report_date"].max()
        fc_dates = [last_date + pd.Timedelta(days=i) for i in range(1, n_forecast_days + 1)]
        all_rows.append(_make_rows(well_id, "LSTM", fc_dates, fc_preds, is_backtest=False))

        logger.info(f"[LSTM] {well_id}: backtest RMSE={metrics['rmse']:.2f}, "
                    f"MAPE={metrics['mape']:.1f}%")

    if all_rows:
        _save_predictions(pd.concat(all_rows, ignore_index=True), LSTM_CMP_PRED_FILE)
    if all_metrics:
        _save_metrics(all_metrics, LSTM_CMP_METRICS_FILE)
    if lc_rows:
        pd.DataFrame(lc_rows).to_csv(LSTM_CMP_LC_FILE, index=False)

    logger.info("====================================")
    logger.info("LSTM BACKTEST + LEARNING CURVE COMPLETED")
    logger.info("====================================")

    return all_metrics


if __name__ == "__main__":
    run_lstm_forecast()
    run_lstm_backtest_and_learning_curve()
