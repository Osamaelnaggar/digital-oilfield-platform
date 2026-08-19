# PURPOSE

# This is the master data quality aggregator for the entire Digital Oilfield platform.

# It consolidates results from:

# Null checks
# Duplicate detection
# Outlier detection

# into a single executive-level data quality report.

# WHAT THIS MODULE DOES
# Aggregation
# Collects all validation outputs
# Merges metrics into one dataset
# Scoring
# Computes overall Data Quality Index (0–100)
# Classification
# GOOD (85–100)
# WARNING (70–84)
# CRITICAL (<70)
# Reporting
# CSV executive report
# Summary dashboard metrics
# Airflow-ready output
# INPUTS
# data/validation_reports/
#     null_check_report.csv
#     duplicate_check_report.csv
#     outlier_detection_report.csv
# OUTPUT
# data/validation_reports/data_quality_summary.csv

# ==========================================================
# FILE: quality/validation_report.py
# ==========================================================

import pandas as pd
from pathlib import Path
import logging
from datetime import datetime

# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REPORT_DIR = PROJECT_ROOT / "data" / "validation_reports"

OUTPUT_FILE = REPORT_DIR / "data_quality_summary.csv"

# ==========================================================
# LOGGING
# ==========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger("VALIDATION_REPORT")

# ==========================================================
# LOAD REPORTS
# ==========================================================

def load_null_report():

    path = REPORT_DIR / "null_check_report.csv"

    if path.exists():
        return pd.read_csv(path)

    return pd.DataFrame()


def load_duplicate_report():

    path = REPORT_DIR / "duplicate_check_report.csv"

    if path.exists():
        return pd.read_csv(path)

    return pd.DataFrame()


def load_outlier_report():

    path = REPORT_DIR / "outlier_detection_report.csv"

    if path.exists():
        return pd.read_csv(path)

    return pd.DataFrame()

# ==========================================================
# DATA QUALITY SCORE
# ==========================================================

def compute_quality_index(null_df, dup_df, out_df):

    score = 100

    # -------------------------
    # NULL PENALTY
    # -------------------------
    if not null_df.empty:

        high_null = null_df[
            null_df["severity"] == "HIGH"
        ]["null_percentage"].sum()

        score -= high_null * 1.2

    # -------------------------
    # DUPLICATE PENALTY
    # -------------------------
    if not dup_df.empty:

        dup_pct = dup_df["duplicate_percentage"].iloc[0]

        score -= dup_pct * 2

    # -------------------------
    # OUTLIER PENALTY
    # -------------------------
    if not out_df.empty and "anomaly_flag" in out_df.columns:

        out_pct = out_df["anomaly_flag"].mean() * 100

        score -= out_pct * 1.5

    return max(round(score, 2), 0)

# ==========================================================
# QUALITY CLASSIFICATION
# ==========================================================

def classify_quality(score):

    if score >= 85:
        return "GOOD"

    elif score >= 70:
        return "WARNING"

    else:
        return "CRITICAL"

# ==========================================================
# MAIN PIPELINE
# ==========================================================

def run_validation_report():

    logger.info("====================================")
    logger.info("VALIDATION REPORT PIPELINE STARTED")
    logger.info("====================================")

    null_df = load_null_report()
    dup_df = load_duplicate_report()
    out_df = load_outlier_report()

    score = compute_quality_index(null_df, dup_df, out_df)

    status = classify_quality(score)

    summary = pd.DataFrame([{
        "timestamp": datetime.now(),
        "data_quality_score": score,
        "quality_status": status,
        "null_issues": len(null_df),
        "duplicate_issues": len(dup_df),
        "outlier_issues": len(out_df)
    }])

    summary.to_csv(OUTPUT_FILE, index=False)

    logger.info("====================================")
    logger.info("VALIDATION REPORT COMPLETED")
    logger.info(f"QUALITY SCORE   : {score}")
    logger.info(f"STATUS          : {status}")
    logger.info(f"OUTPUT FILE     : {OUTPUT_FILE}")
    logger.info("====================================")

    return summary

# ==========================================================
# EXECUTION
# ==========================================================

if __name__ == "__main__":

    run_validation_report()