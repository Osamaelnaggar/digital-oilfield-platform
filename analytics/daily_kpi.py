# PURPOSE

# This module generates daily executive KPIs from production data.

# It is used by:

# Operations teams
# Reservoir engineers
# Management dashboards (Power BI)
# Daily field reporting
# WHAT IT COMPUTES
# Production KPIs
# Total oil production (field + well level)
# Total gas production
# Total water production
# Operational KPIs
# Active wells count
# Average flow time
# Average tubing pressure
# Efficiency KPIs
# Water cut average
# Gas-oil ratio (field level)
# INPUT
# data/processed/clean_production.parquet
# OUTPUT
# data/processed/daily_kpi.csv

# ==========================================================
# FILE: analytics/daily_kpi.py
# ==========================================================

import pandas as pd
from pathlib import Path
import logging

# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "clean_production.parquet"

OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "daily_kpi.csv"

# ==========================================================
# LOGGING
# ==========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("DAILY_KPI_ENGINE")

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
# KPI CALCULATION
# ==========================================================

def calculate_kpis(df: pd.DataFrame):

    kpis = []

    grouped = df.groupby("report_date")

    for date, data in grouped:

        kpis.append({
            "report_date": date,

            # -------------------------
            # PRODUCTION
            # -------------------------
            "total_oil_bpd": data["oil_bpd"].sum(),
            "total_gas_mscfd": data["gas_mscfd"].sum(),
            "total_water_bpd": data["water_bpd"].sum(),

            # -------------------------
            # OPERATIONS
            # -------------------------
            "active_wells": data["well_id"].nunique(),
            "avg_flow_time": data["flow_time"].mean(),
            "avg_tubing_pressure": data["tubing_pressure"].mean(),

            # -------------------------
            # EFFICIENCY
            # -------------------------
            "avg_water_cut": data["water_cut"].mean(),
            "avg_gor": data["gor"].mean()
        })

    return pd.DataFrame(kpis)

# ==========================================================
# MAIN PIPELINE
# ==========================================================

def run_daily_kpi():

    logger.info("====================================")
    logger.info("DAILY KPI GENERATION STARTED")
    logger.info("====================================")

    df = load_data()

    kpi_df = calculate_kpis(df)

    kpi_df.to_csv(OUTPUT_FILE, index=False)

    logger.info("====================================")
    logger.info("DAILY KPI COMPLETED")
    logger.info(f"Output saved: {OUTPUT_FILE}")
    logger.info("====================================")

    return kpi_df

# ==========================================================
# EXECUTION
# ==========================================================

if __name__ == "__main__":

    run_daily_kpi()