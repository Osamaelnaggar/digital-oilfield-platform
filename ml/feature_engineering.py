# PURPOSE

# This module builds machine learning-ready features from production data.

# It converts raw oilfield production into time-series + behavioral features used by:

# Random Forest
# XGBoost
# LSTM forecasting
# WHAT IT CREATES
# Time Features
# day, month, weekday
# seasonal patterns
# Lag Features
# previous day oil production
# rolling averages (3, 7, 14 days)
# Operational Features
# production volatility
# well stability index
# efficiency trends
# INPUT
# data/processed/clean_production.parquet
# OUTPUT
# data/processed/ml_features.parquet

# ==========================================================
# FILE: ml/feature_engineering.py
# ==========================================================

import pandas as pd
import numpy as np
from pathlib import Path
import logging

# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "clean_production.parquet"

OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "ml_features.parquet"

# ==========================================================
# LOGGING
# ==========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("FEATURE_ENGINEERING")

# ==========================================================
# LOAD DATA
# ==========================================================

def load_data():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Missing file: {INPUT_FILE}")

    df = pd.read_parquet(INPUT_FILE)

    logger.info(f"Loaded data: {df.shape}")

    return df

# ==========================================================
# TIME FEATURES
# ==========================================================

def create_time_features(df: pd.DataFrame):

    df["report_date"] = pd.to_datetime(df["report_date"])

    df["day"] = df["report_date"].dt.day
    df["month"] = df["report_date"].dt.month
    df["year"] = df["report_date"].dt.year
    df["weekday"] = df["report_date"].dt.weekday

    return df

# ==========================================================
# LAG FEATURES (PER WELL)
# ==========================================================

def create_lag_features(df: pd.DataFrame):

    df = df.sort_values(["well_id", "report_date"])

    df["oil_lag_1"] = df.groupby("well_id")["oil_bpd"].shift(1)
    df["oil_lag_2"] = df.groupby("well_id")["oil_bpd"].shift(2)
    df["oil_lag_3"] = df.groupby("well_id")["oil_bpd"].shift(3)
    df["oil_lag_7"] = df.groupby("well_id")["oil_bpd"].shift(7)

    df["gas_lag_1"] = df.groupby("well_id")["gas_mscfd"].shift(1)

    return df

# ==========================================================
# DECLINE FEATURES (PER WELL)
# ==========================================================
# Real decline-curve-analysis diagnostics derived from the real oil_bpd
# series — no fabricated values, just standard DCA feature engineering:
# cumulative production, days on production, day-over-day decline rate,
# and a rolling 30-day exponential decline slope (the same quantity Arps
# exponential decline calls "Di", estimated locally as a feature rather
# than fit globally — see ml/arps_decline.py for the actual Arps fit).
#
# decline_rate_pct / decline_slope_30_pct are shift(1)'d per well after
# computing, so row t holds the decline dynamics THROUGH t-1, not t. A
# rolling/pct-change window computed straight off oil_bpd for row t is a
# function of that row's own target value — using it un-shifted as a model
# INPUT feature would let a model reconstruct oil_bpd almost exactly
# (target leakage), inflating every accuracy metric that used it. Shifting
# makes it "the most recent decline trend as of yesterday" — real
# information a forecast actually has at prediction time.

def create_decline_features(df: pd.DataFrame):

    df = df.sort_values(["well_id", "report_date"])

    df["cum_oil_bpd"] = df.groupby("well_id")["oil_bpd"].cumsum()
    df["days_on_prod"] = df.groupby("well_id").cumcount() + 1

    decline_rate = df.groupby("well_id")["oil_bpd"].pct_change() * 100
    decline_rate = decline_rate.replace([np.inf, -np.inf], np.nan)
    df["decline_rate_pct"] = decline_rate
    df["decline_rate_pct"] = df.groupby("well_id")["decline_rate_pct"].shift(1)

    def _rolling_log_slope(s: pd.Series) -> float:
        y = np.log(s.clip(lower=1e-6))
        x = np.arange(len(y))
        if len(x) < 10:
            return np.nan
        slope = np.polyfit(x, y, 1)[0]
        return slope * 100  # approx %/day decline (positive = declining)

    df["decline_slope_30_pct"] = (
        df.groupby("well_id")["oil_bpd"]
        .rolling(30, min_periods=10)
        .apply(_rolling_log_slope, raw=False)
        .reset_index(level=0, drop=True)
    )
    df["decline_slope_30_pct"] = df.groupby("well_id")["decline_slope_30_pct"].shift(1)

    return df

# ==========================================================
# ROLLING STATISTICS
# ==========================================================

def create_rolling_features(df: pd.DataFrame):
    """oil_roll_mean_7 / oil_roll_std_7: TRAILING 7-day stats through
    YESTERDAY, not including today's own oil_bpd. A plain
    .rolling(7).mean() window ending at row t includes oil_bpd at t —
    using that un-shifted as a model input feature to predict oil_bpd at t
    is target leakage (this was a pre-existing bug in the original
    synthetic-data pipeline; fixed here since it directly inflates every
    downstream model's accuracy metrics, LSTM/RF/XGBoost alike)."""

    df = df.sort_values(["well_id", "report_date"])

    df["oil_roll_mean_7"] = (
        df.groupby("well_id")["oil_bpd"]
        .rolling(7)
        .mean()
        .reset_index(level=0, drop=True)
    )
    df["oil_roll_mean_7"] = df.groupby("well_id")["oil_roll_mean_7"].shift(1)

    df["oil_roll_std_7"] = (
        df.groupby("well_id")["oil_bpd"]
        .rolling(7)
        .std()
        .reset_index(level=0, drop=True)
    )
    df["oil_roll_std_7"] = df.groupby("well_id")["oil_roll_std_7"].shift(1)

    return df

# ==========================================================
# OPERATIONAL FEATURES
# ==========================================================

def create_operational_features(df: pd.DataFrame):
    """production_index used to be oil_bpd / flow_time — literally a
    rescaled copy of the row's own target column, the worst kind of
    leakage (a model can reconstruct oil_bpd from it almost exactly).
    Redefined here using oil_lag_1 (yesterday's real rate, already safe)
    instead — a legitimate 'recent rate normalized by today's operating
    hours' feature with no leakage."""

    df["production_index"] = df["oil_lag_1"] / (df["flow_time"] + 1e-6)

    df["volatility"] = df["oil_roll_std_7"] / (df["oil_roll_mean_7"] + 1e-6)

    df["stability_score"] = 1 / (df["volatility"] + 1e-6)

    return df

# ==========================================================
# CLEANUP
# ==========================================================

def clean_features(df: pd.DataFrame):

    df = df.replace([np.inf, -np.inf], np.nan)

    df = df.fillna(0)

    return df

# ==========================================================
# MAIN PIPELINE
# ==========================================================

def run_feature_engineering():

    logger.info("====================================")
    logger.info("FEATURE ENGINEERING STARTED")
    logger.info("====================================")

    df = load_data()

    df = create_time_features(df)
    df = create_lag_features(df)
    df = create_rolling_features(df)
    df = create_operational_features(df)
    df = create_decline_features(df)

    df = clean_features(df)

    df.to_parquet(OUTPUT_FILE, index=False)

    logger.info("====================================")
    logger.info("FEATURE ENGINEERING COMPLETED")
    logger.info(f"Output saved: {OUTPUT_FILE}")
    logger.info("====================================")

    return df

# ==========================================================
# EXECUTION
# ==========================================================

if __name__ == "__main__":

    run_feature_engineering()