# PURPOSE

# This module generates enterprise monthly KPIs for oilfield performance analysis.

# It aggregates daily production data into strategic monthly insights used by:

# Asset managers
# Reservoir engineers
# Executive dashboards (Power BI)
# Production optimization teams
# WHAT IT COMPUTES
# Monthly Production
# Total oil production
# Total gas production
# Total water production
# Reservoir / Performance Trends
# Monthly average water cut
# Monthly average GOR
# Flow efficiency trends
# Operational Insights
# Average active wells
# Production stability index
# Month-over-month change signals
# INPUT
# data/processed/clean_production.parquet
# OUTPUT
# data/processed/monthly_kpi.csv

# ==========================================================
# FILE: analytics/monthly_kpi.py
# ==========================================================

import pandas as pd
from pathlib import Path
import logging

# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "clean_production.parquet"

OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "monthly_kpi.csv"

# ==========================================================
# LOGGING
# ==========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("MONTHLY_KPI_ENGINE")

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
# PREPARE MONTH FIELD
# ==========================================================

def prepare_month(df: pd.DataFrame):

    df["report_date"] = pd.to_datetime(df["report_date"])

    df["year_month"] = df["report_date"].dt.to_period("M")

    return df

# ==========================================================
# MONTHLY KPI CALCULATION
# ==========================================================

def calculate_monthly_kpis(df: pd.DataFrame):

    monthly = df.groupby("year_month").agg({

        # -------------------------
        # PRODUCTION
        # -------------------------
        "oil_bpd": "sum",
        "gas_mscfd": "sum",
        "water_bpd": "sum",

        # -------------------------
        # OPERATIONS
        # -------------------------
        "well_id": "nunique",
        "flow_time": "mean",
        "tubing_pressure": "mean",

        # -------------------------
        # EFFICIENCY
        # -------------------------
        "water_cut": "mean",
        "gor": "mean",
        "flow_efficiency": "mean"

    }).reset_index()

    # Rename columns for clarity
    monthly.rename(columns={
        "oil_bpd": "monthly_oil",
        "gas_mscfd": "monthly_gas",
        "water_bpd": "monthly_water",
        "well_id": "active_wells"
    }, inplace=True)

    return monthly

# ==========================================================
# MOM (MONTH-OVER-MONTH) GROWTH
# ==========================================================

def add_growth_metrics(df: pd.DataFrame):

    df = df.sort_values("year_month")

    df["oil_mom_change_%"] = df["monthly_oil"].pct_change() * 100
    df["gas_mom_change_%"] = df["monthly_gas"].pct_change() * 100
    df["water_mom_change_%"] = df["monthly_water"].pct_change() * 100

    return df

# ==========================================================
# MAIN PIPELINE
# ==========================================================

def run_monthly_kpi():

    logger.info("====================================")
    logger.info("MONTHLY KPI GENERATION STARTED")
    logger.info("====================================")

    df = load_data()

    df = prepare_month(df)

    monthly_df = calculate_monthly_kpis(df)

    monthly_df = add_growth_metrics(monthly_df)

    monthly_df.to_csv(OUTPUT_FILE, index=False)

    logger.info("====================================")
    logger.info("MONTHLY KPI COMPLETED")
    logger.info(f"Output saved: {OUTPUT_FILE}")
    logger.info("====================================")

    return monthly_df

# ==========================================================
# EXECUTION
# ==========================================================

if __name__ == "__main__":

    run_monthly_kpi()