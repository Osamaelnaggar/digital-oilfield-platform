# PURPOSE

# Enterprise-grade duplicate detection engine

# Detects:
# Duplicate rows per well per day
# Repeated production reports
# Data pipeline re-ingestion issues
# Multiple file ingestion overlaps
# Produces:
# Duplicate report
# Quality score penalty
# Audit log

# ==========================================================
# FILE: quality/duplicate_check.py
# ==========================================================

import pandas as pd
from pathlib import Path
import logging
from datetime import datetime

# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "clean_production.parquet"

OUTPUT_DIR = PROJECT_ROOT / "data" / "validation_reports"
OUTPUT_FILE = OUTPUT_DIR / "duplicate_check_report.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================================
# LOGGING
# ==========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger("DUPLICATE_ENGINE")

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
# DUPLICATE DETECTION
# ==========================================================

def detect_duplicates(df: pd.DataFrame):

    # Define business key
    key_columns = ["report_date", "well_id"]

    duplicate_mask = df.duplicated(subset=key_columns, keep=False)

    df["is_duplicate"] = duplicate_mask

    duplicate_rows = df[df["is_duplicate"]]

    summary = {
        "total_rows": len(df),
        "duplicate_rows": len(duplicate_rows),
        "duplicate_percentage": round(
            (len(duplicate_rows) / len(df)) * 100,
            2
        )
    }

    return df, duplicate_rows, summary

# ==========================================================
# QUALITY SCORE IMPACT
# ==========================================================

def compute_penalty(summary: dict):

    penalty = summary["duplicate_percentage"] * 2

    score = max(100 - penalty, 0)

    return round(score, 2)

# ==========================================================
# SAVE REPORT
# ==========================================================

def save_report(duplicates_df: pd.DataFrame):

    duplicates_df.to_csv(OUTPUT_FILE, index=False)

# ==========================================================
# MAIN PIPELINE
# ==========================================================

def run_duplicate_check():

    logger.info("====================================")
    logger.info("DUPLICATE CHECK STARTED")
    logger.info("====================================")

    df = load_data()

    df, duplicates_df, summary = detect_duplicates(df)

    score = compute_penalty(summary)

    save_report(duplicates_df)

    logger.info("====================================")
    logger.info("DUPLICATE CHECK COMPLETED")
    logger.info(f"Duplicate Rows     : {summary['duplicate_rows']}")
    logger.info(f"Duplicate %        : {summary['duplicate_percentage']}%")
    logger.info(f"Quality Score      : {score}/100")
    logger.info(f"Report saved       : {OUTPUT_FILE}")
    logger.info("====================================")

    return {
        "summary": summary,
        "score": score
    }

# ==========================================================
# EXECUTION
# ==========================================================

if __name__ == "__main__":

    run_duplicate_check()