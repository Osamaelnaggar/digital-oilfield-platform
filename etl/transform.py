# PURPOSE

# This is the industrial transformation layer of the Digital Oilfield platform.

# It converts raw staging data into business-ready, analytics-grade datasets.

# WHAT THIS MODULE DOES
# Data Cleaning
# Handles missing values
# Removes invalid rows
# Enforces correct data types
# Feature Engineering (Oil & Gas Domain)
# Water Cut
# Gas Oil Ratio (GOR)
# Productivity Index (PI)
# Daily normalized rates
# Data Quality Flags
# Outlier detection (Z-score)
# Zero production flags
# Downtime detection
# Output
# Clean dataset ready for PostgreSQL + ML
# INPUT
# data/processed/staging_production.parquet
# OUTPUT
# data/processed/clean_production.parquet

# ==========================================================
# FILE: etl/transform.py
# ==========================================================

import pandas as pd
import numpy as np
from pathlib import Path
import logging

# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

STAGING_FILE = PROJECT_ROOT / "data" / "processed" / "staging_production.parquet"
CLEAN_FILE = PROJECT_ROOT / "data" / "processed" / "clean_production.parquet"

# ==========================================================
# LOGGING
# ==========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger("TRANSFORM_ENGINE")

# ==========================================================
# LOAD DATA
# ==========================================================

def load_data():

    if not STAGING_FILE.exists():
        raise FileNotFoundError(f"Missing staging file: {STAGING_FILE}")

    df = pd.read_parquet(STAGING_FILE)

    logger.info(f"Loaded staging data: {df.shape}")

    return df

# ==========================================================
# CLEAN BASIC DATA
# ==========================================================

def clean_basic(df: pd.DataFrame) -> pd.DataFrame:

    # Remove duplicates
    df = df.drop_duplicates()

    # Handle missing values
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())

    # Remove negative production values (invalid)
    df = df[df["oil_bpd"] >= 0]
    df = df[df["gas_mscfd"] >= 0]
    df = df[df["water_bpd"] >= 0]

    return df

# ==========================================================
# FEATURE ENGINEERING
# ==========================================================

def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:

    # ------------------------------------------
    # WATER CUT
    # ------------------------------------------
    df["water_cut"] = df["water_bpd"] / (
        df["oil_bpd"] + df["water_bpd"] + 1e-6
    )

    # ------------------------------------------
    # GAS OIL RATIO (GOR)
    # ------------------------------------------
    df["gor"] = df["gas_mscfd"] / (df["oil_bpd"] + 1e-6)

    # ------------------------------------------
    # PRODUCTIVITY INDEX (simplified)
    # ------------------------------------------
    df["pi"] = df["oil_bpd"] / (df["choke_size"] + 1e-6)

    # ------------------------------------------
    # NORMALIZED FLOW EFFICIENCY
    # ------------------------------------------
    df["flow_efficiency"] = df["flow_time"] / 24.0

    return df

# ==========================================================
# OUTLIER DETECTION (Z-SCORE)
# ==========================================================

def detect_outliers(df: pd.DataFrame, col: str, threshold=3):

    mean = df[col].mean()
    std = df[col].std()

    df[f"{col}_zscore"] = (df[col] - mean) / (std + 1e-6)

    df[f"{col}_outlier"] = (
        df[f"{col}_zscore"].abs() > threshold
    )

    return df

# ==========================================================
# APPLY OUTLIER DETECTION
# ==========================================================

def apply_outlier_detection(df: pd.DataFrame) -> pd.DataFrame:

    cols = ["oil_bpd", "gas_mscfd", "water_bpd", "flow_time"]

    for col in cols:
        df = detect_outliers(df, col)

    return df

# ==========================================================
# BUSINESS RULES
# ==========================================================

def apply_business_rules(df: pd.DataFrame) -> pd.DataFrame:

    # Flag zero production wells
    df["dead_well_flag"] = df["oil_bpd"] < 10

    # High water cut warning
    df["high_water_cut_flag"] = df["water_cut"] > 0.7

    # Low efficiency flag
    df["low_efficiency_flag"] = df["flow_efficiency"] < 0.5

    return df

# ==========================================================
# MAIN PIPELINE
# ==========================================================

def run_transformation():

    logger.info("====================================")
    logger.info("TRANSFORMATION PIPELINE STARTED")
    logger.info("====================================")

    df = load_data()

    df = clean_basic(df)

    df = feature_engineering(df)

    df = apply_outlier_detection(df)

    df = apply_business_rules(df)

    logger.info(f"Final transformed dataset: {df.shape}")

    df.to_parquet(CLEAN_FILE, index=False)

    logger.info("====================================")
    logger.info("TRANSFORMATION COMPLETED")
    logger.info(f"Output saved: {CLEAN_FILE}")
    logger.info("====================================")

    return df

# ==========================================================
# EXECUTION
# ==========================================================

if __name__ == "__main__":

    run_transformation()