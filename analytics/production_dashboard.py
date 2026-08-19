# PURPOSE

# This module prepares Power BI-ready datasets for the Digital Oilfield Platform.

# It acts as the semantic layer between raw data and dashboards.

# WHAT IT GENERATES
# Dashboard Tables
# Field-level production summary
# Well performance ranking
# Daily operational KPIs
# Monthly trend views
# Efficiency indicators
# BI Compatibility
# Clean column naming
# Aggregated datasets
# No raw noise / no duplicates
# INPUT
# data/processed/clean_production.parquet
# OUTPUT
# data/processed/powerbi_dashboard_dataset.csv

# ==========================================================
# FILE: analytics/production_dashboard.py
# ==========================================================

import pandas as pd
from pathlib import Path
import logging

# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "clean_production.parquet"

OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "powerbi_dashboard_dataset.csv"

# ==========================================================
# LOGGING
# ==========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("DASHBOARD_ENGINE")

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
# FIELD LEVEL SUMMARY
# ==========================================================

def field_summary(df: pd.DataFrame):

    return df.groupby("report_date").agg({

        "oil_bpd": "sum",
        "gas_mscfd": "sum",
        "water_bpd": "sum",
        "well_id": "nunique",
        "flow_time": "mean",
        "water_cut": "mean",
        "gor": "mean"

    }).reset_index()

# ==========================================================
# WELL PERFORMANCE RANKING
# ==========================================================

def well_ranking(df: pd.DataFrame):

    ranking = df.groupby("well_id").agg({

        "oil_bpd": "sum",
        "water_cut": "mean",
        "flow_efficiency": "mean"

    }).reset_index()

    ranking["performance_score"] = (
        ranking["oil_bpd"] * 0.6
        - ranking["water_cut"] * 100 * 0.3
        + ranking["flow_efficiency"] * 100 * 0.1
    )

    ranking = ranking.sort_values("performance_score", ascending=False)

    return ranking

# ==========================================================
# MONTHLY SNAPSHOT
# ==========================================================

def monthly_snapshot(df: pd.DataFrame):

    df["report_date"] = pd.to_datetime(df["report_date"])
    df["month"] = df["report_date"].dt.to_period("M")

    snapshot = df.groupby("month").agg({

        "oil_bpd": "sum",
        "gas_mscfd": "sum",
        "water_bpd": "sum",
        "well_id": "nunique"

    }).reset_index()

    return snapshot

# ==========================================================
# MAIN PIPELINE
# ==========================================================

def run_dashboard():

    logger.info("====================================")
    logger.info("DASHBOARD DATA PREPARATION STARTED")
    logger.info("====================================")

    df = load_data()

    field_df = field_summary(df)
    well_df = well_ranking(df)
    monthly_df = monthly_snapshot(df)

    # Add source labels for Power BI model
    field_df["dataset"] = "field_summary"
    well_df["dataset"] = "well_ranking"
    monthly_df["dataset"] = "monthly_snapshot"

    final_df = pd.concat([field_df, well_df, monthly_df], ignore_index=True, sort=False)

    final_df.to_csv(OUTPUT_FILE, index=False)

    logger.info("====================================")
    logger.info("DASHBOARD DATA READY")
    logger.info(f"Output saved: {OUTPUT_FILE}")
    logger.info("====================================")

    return final_df

# ==========================================================
# EXECUTION
# ==========================================================

if __name__ == "__main__":

    run_dashboard()