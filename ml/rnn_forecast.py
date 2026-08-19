# PURPOSE
#
# Simple (vanilla) RNN deep learning forecaster for real Volve oil
# production, per well — one of the six models compared in the
# dashboard's Model Comparison tab. Same sliding-window sequence approach
# as ml/lstm_forecast.py (predict the next day's rate from the last
# WINDOW_SIZE days), but with plain SimpleRNN cells instead of LSTM's
# gated memory cells — a deliberately simpler recurrent architecture,
# useful as a baseline against LSTM to see whether LSTM's extra gating
# complexity is actually earning its keep on this dataset. (This module
# replaces an earlier CNN forecaster that was removed from the six-model
# lineup in favor of this second recurrent architecture.)
#
# Same backtest + future-forecast methodology as every other model here —
# see ml/model_utils.py.
#
# INPUT
#   data/processed/ml_features.parquet (via ml/model_utils.py)
# OUTPUTS
#   data/models/rnn_model_<well>.h5
#   ml/output/rnn_predictions.csv        (unified schema, backtest + future)
#   ml/output/rnn_forecast_metrics.csv   (MAE/RMSE/MAPE/R2 per well, backtest)
#   ml/output/rnn_learning_curve.csv     (loss/val_loss per epoch — real training curve)
#
# ==========================================================
# FILE: ml/rnn_forecast.py
# ==========================================================

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense, Dropout

from ml.model_utils import (
    OUTPUT_DIR, TEST_DAYS, N_FORECAST_DAYS,
    load_features, get_well_history, default_forecast_wells, chrono_split,
    compute_metrics, make_rows, save_predictions, save_metrics,
    create_windowed_sequences, recursive_seq_forecast,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("RNN_MODEL")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "data" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

PRED_FILE = "rnn_predictions.csv"
METRICS_FILE = "rnn_forecast_metrics.csv"
LC_FILE = OUTPUT_DIR / "rnn_learning_curve.csv"

WINDOW_SIZE = 10
EPOCHS = 30


def build_rnn(input_shape):
    model = Sequential([
        SimpleRNN(64, return_sequences=True, activation="tanh", input_shape=input_shape),
        SimpleRNN(32, activation="tanh"),
        Dropout(0.1),
        Dense(16, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    return model


def train_rnn(series: np.ndarray, window_size: int = WINDOW_SIZE, epochs: int = EPOCHS,
              validation_split: float = 0.1):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(series.reshape(-1, 1))
    X, y = create_windowed_sequences(scaled, window_size)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    model = build_rnn((X.shape[1], X.shape[2]))
    history = model.fit(X, y, epochs=epochs, batch_size=16, verbose=0,
                         validation_split=validation_split)
    return model, scaler, history


def run_rnn_forecast(wells: list = None, test_days: int = TEST_DAYS,
                      n_forecast_days: int = N_FORECAST_DAYS, window_size: int = WINDOW_SIZE):
    logger.info("====================================")
    logger.info("RNN FORECAST STARTED")
    logger.info("====================================")

    df = load_features()
    wells = wells or default_forecast_wells(df)

    all_rows, all_metrics, lc_rows = [], [], []

    for well_id in wells:
        w = get_well_history(well_id, df)
        if len(w) < 150:
            logger.warning(f"skipping {well_id} — only {len(w)} rows (need > window*10ish)")
            continue

        train, test = chrono_split(w, test_days)
        if len(train) < window_size + 30 or len(test) < 5:
            logger.warning(f"skipping backtest for {well_id} — not enough data")
            continue

        # ---- backtest: train on train only, recursively forecast len(test) steps ----
        model, scaler, history = train_rnn(train["oil_bpd"].values)
        for epoch, (loss, val_loss) in enumerate(
                zip(history.history["loss"], history.history.get("val_loss", [])), start=1):
            lc_rows.append({"model_name": "RNN", "well_id": well_id, "epoch": epoch,
                             "loss": loss, "val_loss": val_loss})

        last_window = scaler.transform(train["oil_bpd"].values[-window_size:].reshape(-1, 1)).flatten()
        bt_preds = recursive_seq_forecast(model, scaler, last_window, len(test), window_size)

        metrics = compute_metrics(test["oil_bpd"].values, bt_preds)
        metrics.update({"well_id": well_id, "model_name": "RNN"})
        all_metrics.append(metrics)
        all_rows.append(make_rows(well_id, "RNN", test["report_date"].values,
                                   bt_preds, is_backtest=True))

        # ---- future forecast: retrain on ALL real data for this well ----
        fc_model, fc_scaler, _ = train_rnn(w["oil_bpd"].values)
        fc_last_window = fc_scaler.transform(
            w["oil_bpd"].values[-window_size:].reshape(-1, 1)).flatten()
        fc_preds = recursive_seq_forecast(fc_model, fc_scaler, fc_last_window,
                                           n_forecast_days, window_size)
        last_date = w["report_date"].max()
        fc_dates = [last_date + pd.Timedelta(days=i) for i in range(1, n_forecast_days + 1)]
        all_rows.append(make_rows(well_id, "RNN", fc_dates, fc_preds, is_backtest=False))
        fc_model.save(MODEL_DIR / f"rnn_model_{well_id.replace('/', '-')}.h5")

        logger.info(f"[RNN] {well_id}: backtest RMSE={metrics['rmse']:.2f}, "
                    f"MAPE={metrics['mape']:.1f}%")

    if all_rows:
        save_predictions(pd.concat(all_rows, ignore_index=True), PRED_FILE)
    if all_metrics:
        save_metrics(all_metrics, METRICS_FILE)
    if lc_rows:
        pd.DataFrame(lc_rows).to_csv(LC_FILE, index=False)

    logger.info("====================================")
    logger.info("RNN FORECAST COMPLETED")
    logger.info("====================================")

    return all_metrics


if __name__ == "__main__":
    run_rnn_forecast()
