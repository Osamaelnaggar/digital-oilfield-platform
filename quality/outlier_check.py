# PURPOSE

# This module implements industrial-grade anomaly detection for oilfield production data.

# Detects:
# Production spikes (oil/gas/water)
# Sudden shutdown behavior
# Pressure anomalies
# Statistical outliers (Z-score + IQR)
# Well-level abnormal patterns
# Outputs:
# Outlier flags per column
# Anomaly severity score
# Validation report for monitoring + Airflow alerts

# ==========================================================
# FILE: quality/outlier_detection.py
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

OUTPUT_DIR = PROJECT_ROOT / "data" / "validation_reports"
OUTPUT_FILE = OUTPUT_DIR / "outlier_detection_report.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================================
# LOGGING
# ==========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger("OUTLIER_ENGINE")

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
# Z-SCORE OUTLIERS
# ==========================================================

def zscore_outliers(df, col, threshold=3):

    mean = df[col].mean()
    std = df[col].std()

    df[f"{col}_zscore"] = (df[col] - mean) / (std + 1e-6)

    df[f"{col}_z_outlier"] = df[f"{col}_zscore"].abs() > threshold

    return df

# ==========================================================
# IQR OUTLIERS
# ==========================================================

def iqr_outliers(df, col):

    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)

    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    df[f"{col}_iqr_outlier"] = (
        (df[col] < lower_bound) |
        (df[col] > upper_bound)
    )

    return df

# ==========================================================
# APPLY OUTLIERS
# ==========================================================

def detect_outliers(df):

    cols = ["oil_bpd", "gas_mscfd", "water_bpd", "flow_time", "tubing_pressure"]

    for col in cols:

        df = zscore_outliers(df, col)
        df = iqr_outliers(df, col)

    return df

# ==========================================================
# ANOMALY SCORE
# ==========================================================

def compute_anomaly_score(df):

    outlier_cols = [c for c in df.columns if "outlier" in c]

    df["anomaly_score"] = df[outlier_cols].sum(axis=1)

    df["anomaly_flag"] = df["anomaly_score"] > 2

    return df

# ==========================================================
# SUMMARY METRICS
# ==========================================================

def generate_summary(df):

    summary = {
        "total_rows": len(df),
        "total_outliers": int(df["anomaly_flag"].sum()),
        "outlier_percentage": round(
            df["anomaly_flag"].mean() * 100,
            2
        )
    }

    return summary

# ==========================================================
# SAVE REPORT
# ==========================================================

def save_report(df):

    df.to_csv(OUTPUT_FILE, index=False)

# ==========================================================
# MAIN PIPELINE
# ==========================================================

def run_outlier_detection():

    logger.info("====================================")
    logger.info("OUTLIER DETECTION STARTED")
    logger.info("====================================")

    df = load_data()

    df = detect_outliers(df)

    df = compute_anomaly_score(df)

    summary = generate_summary(df)

    save_report(df)

    logger.info("====================================")
    logger.info("OUTLIER DETECTION COMPLETED")
    logger.info(f"Outliers Found   : {summary['total_outliers']}")
    logger.info(f"Outlier %        : {summary['outlier_percentage']}%")
    logger.info(f"Report Saved     : {OUTPUT_FILE}")
    logger.info("====================================")

    return summary

# ==========================================================
# EXECUTION
# ==========================================================

if __name__ == "__main__":

    run_outlier_detection()