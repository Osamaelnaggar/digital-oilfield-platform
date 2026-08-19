# PURPOSE

# This module acts as the ML model benchmarking engine for the Digital Oilfield Platform.

# It compares multiple models and decides the best production forecasting model.

# MODELS COMPARED
# Random Forest
# XGBoost
# WHAT IT DOES
# Evaluation Metrics
# MAE (Mean Absolute Error)
# RMSE (Root Mean Squared Error)
# Decision Logic
# Select model with lowest RMSE
# Generate ranking report
# Output
# Model comparison table
# Best model indicator
# Saved CSV report for governance
# INPUTS
# data/predictions/rf_predictions.csv
# data/predictions/xgb_predictions.csv
# OUTPUT
# data/processed/model_comparison_report.csv

# ==========================================================
# FILE: ml/compare_models.py
# ==========================================================

import pandas as pd
from pathlib import Path
import logging

# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RF_FILE = PROJECT_ROOT / "data" / "predictions" / "rf_predictions.csv"
XGB_FILE = PROJECT_ROOT / "data" / "predictions" / "xgb_predictions.csv"

OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "model_comparison_report.csv"

# ==========================================================
# LOGGING
# ==========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("MODEL_COMPARISON")

# ==========================================================
# LOAD DATA
# ==========================================================

def load_predictions():

    rf = pd.read_csv(RF_FILE)
    xgb = pd.read_csv(XGB_FILE)

    logger.info(f"RF predictions: {rf.shape}")
    logger.info(f"XGB predictions: {xgb.shape}")

    return rf, xgb

# ==========================================================
# METRICS CALCULATION
# ==========================================================

def calculate_metrics(df, pred_col="predicted_oil_bpd"):

    error = df["oil_bpd"] - df[pred_col]

    mae = abs(error).mean()
    rmse = (error ** 2).mean() ** 0.5

    return mae, rmse

# ==========================================================
# COMPARE MODELS
# ==========================================================

def run_comparison():

    rf, xgb = load_predictions()

    rf_mae, rf_rmse = calculate_metrics(rf, "predicted_oil_bpd")
    xgb_mae, xgb_rmse = calculate_metrics(xgb, "predicted_oil_bpd")

    results = pd.DataFrame([
        {
            "model": "RandomForest",
            "MAE": rf_mae,
            "RMSE": rf_rmse
        },
        {
            "model": "XGBoost",
            "MAE": xgb_mae,
            "RMSE": xgb_rmse
        }
    ])

    best_model = results.sort_values("RMSE").iloc[0]["model"]

    results["best_model"] = results["model"] == best_model

    results.to_csv(OUTPUT_FILE, index=False)

    logger.info("====================================")
    logger.info("MODEL COMPARISON COMPLETED")
    logger.info(f"Best Model: {best_model}")
    logger.info(f"Report saved: {OUTPUT_FILE}")
    logger.info("====================================")

    return results

# ==========================================================
# SIX-MODEL COMPARISON (Random Forest, XGBoost, Arps, ARIMA, RNN, LSTM)
# ==========================================================
# The two-model comparison above (run_comparison()) is left untouched —
# it compares the ORIGINAL global row-level RF/XGBoost models against
# each other via data/predictions/*.csv, and is the historical
# governance report. This is separate and additive: it compares all SIX
# forecasting approaches on the SAME per-well chronological backtest (see
# ml/model_utils.py) — the last 60 real days held out, actuals vs each
# model's prediction — which is what the dashboard's Model Comparison tab
# reads.

from ml.model_utils import OUTPUT_DIR

SIX_MODEL_METRICS_FILES = {
    "RandomForest": "randomforest_forecast_metrics.csv",
    "XGBoost": "xgboost_forecast_metrics.csv",
    "Arps": "arps_forecast_metrics.csv",
    "ARIMA": "arima_forecast_metrics.csv",
    "RNN": "rnn_forecast_metrics.csv",
    "LSTM": "lstm_forecast_metrics.csv",
}

SIX_MODEL_PER_WELL_FILE = OUTPUT_DIR / "six_model_comparison.csv"
SIX_MODEL_SUMMARY_FILE = OUTPUT_DIR / "six_model_comparison_summary.csv"


def run_six_model_comparison():
    """Reads whichever of the 6 models' *_forecast_metrics.csv files exist
    (a model that hasn't been (re)run yet is simply skipped, not treated
    as an error — lets this run after only some of the 6 scripts have
    executed) and produces:
      - six_model_comparison.csv: one row per (well_id, model) with
        MAE/RMSE/MAPE/R2 from the real backtest, plus a per-well RMSE rank.
      - six_model_comparison_summary.csv: one row per model, averaged
        across all wells it was scored on, with an overall rank.
    """
    frames = []
    for model_name, filename in SIX_MODEL_METRICS_FILES.items():
        f = OUTPUT_DIR / filename
        if f.exists():
            df = pd.read_csv(f)
            df["model_name"] = model_name
            frames.append(df)
        else:
            logger.warning(f"{filename} not found — run ml/{model_name.lower()}* first. Skipping.")

    if not frames:
        logger.warning("No per-well forecast metrics found yet — nothing to compare.")
        return pd.DataFrame(), pd.DataFrame()

    per_well = pd.concat(frames, ignore_index=True)
    per_well = per_well[["well_id", "model_name", "mae", "rmse", "mape", "r2", "n"]]
    per_well["rmse_rank_in_well"] = per_well.groupby("well_id")["rmse"].rank(method="min")
    per_well = per_well.sort_values(["well_id", "rmse_rank_in_well"])
    per_well.to_csv(SIX_MODEL_PER_WELL_FILE, index=False)

    summary = (
        per_well.groupby("model_name")
        .agg(wells_scored=("well_id", "nunique"), mae_mean=("mae", "mean"),
             rmse_mean=("rmse", "mean"), mape_mean=("mape", "mean"), r2_mean=("r2", "mean"))
        .reset_index()
    )
    summary["overall_rank"] = summary["rmse_mean"].rank(method="min")
    summary = summary.sort_values("overall_rank")
    summary.to_csv(SIX_MODEL_SUMMARY_FILE, index=False)

    logger.info("====================================")
    logger.info("SIX-MODEL COMPARISON COMPLETED")
    logger.info(f"Per-well report : {SIX_MODEL_PER_WELL_FILE}")
    logger.info(f"Summary report  : {SIX_MODEL_SUMMARY_FILE}")
    logger.info(f"Best model (avg RMSE across wells): {summary.iloc[0]['model_name']}")
    logger.info("====================================")

    return per_well, summary


# ==========================================================
# EXECUTION
# ==========================================================

if __name__ == "__main__":

    run_comparison()
    run_six_model_comparison()