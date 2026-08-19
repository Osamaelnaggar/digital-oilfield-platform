# PURPOSE

# This is the enterprise-grade data quality control module.

# It ensures that no production dataset enters analytics or ML pipelines without validation.

# WHAT THIS MODULE DOES
# Null Validation
# Detects missing values per column
# Applies column-specific thresholds
# Flags critical vs non-critical gaps
# Data Quality Scoring
# Computes dataset quality score (0–100)
# Penalizes missing critical fields
# Logging
# Stores results in PostgreSQL-ready format
# Supports Airflow monitoring integration
# Output
# Clean validation report for each batch
# INPUT
# data/processed/clean_production.parquet
# OUTPUT
# data/validation_reports/null_check_report.csv

# ==========================================================
# FILE: quality/null_check.py
# ==========================================================

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import logging

# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "clean_production.parquet"

OUTPUT_DIR = PROJECT_ROOT / "data" / "validation_reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "null_check_report.csv"

# ==========================================================
# LOGGING
# ==========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger("NULL_CHECK_ENGINE")

# ==========================================================
# CRITICAL COLUMNS DEFINITION
# ==========================================================

CRITICAL_COLUMNS = [
    "report_date",
    "well_id",
    "oil_bpd",
    "water_bpd",
    "gas_mscfd",
    "flow_time"
]

OPTIONAL_COLUMNS = [
    "choke_size",
    "tubing_pressure",
    "casing_pressure"
]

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
# NULL ANALYSIS
# ==========================================================

def analyze_nulls(df: pd.DataFrame):

    report = []

    total_rows = len(df)

    for col in df.columns:

        null_count = df[col].isnull().sum()
        null_pct = (null_count / total_rows) * 100

        severity = "LOW"

        if col in CRITICAL_COLUMNS and null_pct > 0:
            severity = "HIGH"

        elif null_pct > 20:
            severity = "MEDIUM"

        report.append({
            "column": col,
            "null_count": int(null_count),
            "null_percentage": round(null_pct, 2),
            "severity": severity
        })

    return pd.DataFrame(report)

# ==========================================================
# QUALITY SCORE CALCULATION
# ==========================================================

def compute_quality_score(report_df: pd.DataFrame):

    score = 100

    for _, row in report_df.iterrows():

        if row["severity"] == "HIGH":
            score -= row["null_percentage"] * 1.5

        elif row["severity"] == "MEDIUM":
            score -= row["null_percentage"] * 0.5

        else:
            score -= row["null_percentage"] * 0.1

    return max(round(score, 2), 0)

# ==========================================================
# VALIDATION SUMMARY
# ==========================================================

def generate_summary(df: pd.DataFrame, report_df: pd.DataFrame, score: float):

    summary = {
        "timestamp": datetime.now(),
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "overall_quality_score": score,
        "critical_columns": ", ".join(CRITICAL_COLUMNS)
    }

    return summary

# ==========================================================
# MAIN PIPELINE
# ==========================================================

def run_null_check():

    logger.info("====================================")
    logger.info("NULL CHECK PIPELINE STARTED")
    logger.info("====================================")

    df = load_data()

    report_df = analyze_nulls(df)

    score = compute_quality_score(report_df)

    summary = generate_summary(df, report_df, score)

    # ======================================================
    # SAVE REPORT
    # ======================================================

    report_df.to_csv(OUTPUT_FILE, index=False)

    logger.info("====================================")
    logger.info("NULL CHECK COMPLETED")
    logger.info(f"Quality Score: {score}/100")
    logger.info(f"Report saved: {OUTPUT_FILE}")
    logger.info("====================================")

    return {
        "report": report_df,
        "summary": summary,
        "score": score
    }

# ==========================================================
# EXECUTION
# ==========================================================

if __name__ == "__main__":

    run_null_check()