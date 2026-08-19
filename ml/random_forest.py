# PURPOSE

# This module trains a production-grade Random Forest model for oil production forecasting.

# It is used to:

# Predict daily oil production (oil_bpd)
# Capture nonlinear well behavior
# Serve as a baseline ML model in the platform
# INPUT
# data/processed/ml_features.parquet
# OUTPUTS
# data/models/random_forest_model.pkl
# data/predictions/rf_predictions.csv

# ==========================================================
# FILE: ml/random_forest.py
# ==========================================================

import pandas as pd
import numpy as np
from pathlib import Path
import logging
import pickle

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "ml_features.parquet"

MODEL_DIR = PROJECT_ROOT / "data" / "models"
PRED_DIR = PROJECT_ROOT / "data" / "predictions"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
PRED_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = MODEL_DIR / "random_forest_model.pkl"
PRED_FILE = PRED_DIR / "rf_predictions.csv"

# ==========================================================
# LOGGING
# ==========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("RANDOM_FOREST_MODEL")

# ==========================================================
# LOAD DATA
# ==========================================================

def load_data():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Missing file: {INPUT_FILE}")

    df = pd.read_parquet(INPUT_FILE)

    logger.info(f"Loaded dataset: {df.shape}")

    return df

# ==========================================================
# FEATURE SELECTION
# ==========================================================

def prepare_dataset(df: pd.DataFrame):

    target = "oil_bpd"

    features = [
        "gas_mscfd",
        "water_bpd",
        "flow_time",
        "choke_size",
        "tubing_pressure",
        "casing_pressure",
        "water_cut",
        "gor",
        "oil_lag_1",
        "oil_lag_7",
        "oil_roll_mean_7",
        "oil_roll_std_7",
        "production_index",
        "volatility",
        "stability_score",
        "weekday",
        "month"
    ]

    df = df.dropna()

    X = df[features]
    y = df[target]

    return X, y, df

# ==========================================================
# TRAIN MODEL
# ==========================================================

def train_model(X_train, y_train):

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    return model

# ==========================================================
# EVALUATION
# ==========================================================

def evaluate(model, X_test, y_test):

    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))

    logger.info(f"MAE  : {mae:.4f}")
    logger.info(f"RMSE : {rmse:.4f}")

    return preds, mae, rmse

# ==========================================================
# SAVE MODEL
# ==========================================================

def save_model(model):

    with open(MODEL_FILE, "wb") as f:
        pickle.dump(model, f)

# ==========================================================
# SAVE PREDICTIONS
# ==========================================================

def save_predictions(df_test, preds):

    output = df_test.copy()
    output["predicted_oil_bpd"] = preds

    output.to_csv(PRED_FILE, index=False)

# ==========================================================
# MAIN PIPELINE
# ==========================================================

def train_random_forest():

    logger.info("====================================")
    logger.info("RANDOM FOREST TRAINING STARTED")
    logger.info("====================================")

    df = load_data()

    X, y, df = prepare_dataset(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = train_model(X_train, y_train)

    preds, mae, rmse = evaluate(model, X_test, y_test)

    save_model(model)
    save_predictions(X_test.assign(oil_bpd=y_test), preds)

    logger.info("====================================")
    logger.info("RANDOM FOREST COMPLETED")
    logger.info(f"Model saved : {MODEL_FILE}")
    logger.info(f"Pred saved  : {PRED_FILE}")
    logger.info("====================================")

    return {
        "mae": mae,
        "rmse": rmse
    }

# ==========================================================
# SIX-MODEL COMPARISON: per-well backtest + future forecast +
# learning curve — added for the Model Comparison tab. Does not change
# train_random_forest()'s existing behavior/output files above; this is
# purely additive.
# ==========================================================

from ml.model_utils import (
    TREE_FEATURE_COLS, run_tree_model_pipeline, compute_and_save_learning_curve,
)


def build_rf_model():
    return RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)


def run_forecast_pipeline(wells=None):
    """Per real well: backtest against the last 60 real days, then a 90-day
    future forecast beyond the real data. See ml/model_utils.py for the
    shared recursive-forecasting + metrics methodology used by all 6
    models."""
    logger.info("Random Forest — per-well backtest + future forecast")
    return run_tree_model_pipeline("RandomForest", build_rf_model,
                                    feature_cols=TREE_FEATURE_COLS, wells=wells)


def run_learning_curve():
    df = load_data()
    X, y, _ = prepare_dataset(df)
    return compute_and_save_learning_curve("RandomForest", build_rf_model, X, y)


# ==========================================================
# EXECUTION
# ==========================================================

if __name__ == "__main__":

    train_random_forest()
    run_forecast_pipeline()
    run_learning_curve()