# PURPOSE

# This is the central enterprise logging backbone for the Digital Oilfield Platform.

# It provides:

# Logging Capabilities
# Structured logging (INFO / WARNING / ERROR)
# File-based logs per module
# Timestamped traceability
# Exception stack tracking
# Airflow-compatible logging format
# Why it matters in industry

# This is equivalent to:

# Production SCADA logging layer
# Data pipeline observability layer
# Audit trail for regulatory compliance
# OUTPUT STRUCTURE
# logs/
# ├── etl.log
# ├── quality.log
# ├── airflow.log
# ├── ml.log
# ├── monitoring.log

# ==========================================================
# FILE: monitoring/logger.py
# ==========================================================

import logging
from pathlib import Path

# ==========================================================
# LOG DIRECTORY (AIRFLOW SAFE)
# ==========================================================

LOG_DIR = Path("/opt/airflow/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================================
# FORMAT
# ==========================================================

LOG_FORMAT = logging.Formatter(
    fmt="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

# ==========================================================
# LOGGER FACTORY
# ==========================================================

def get_logger(name: str, log_file: str):

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    if logger.handlers:
        return logger

    # FULL FILE PATH (THIS IS THE FIX)
    file_path = LOG_DIR / log_file

    file_handler = logging.FileHandler(file_path)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(LOG_FORMAT)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(LOG_FORMAT)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger

# ==========================================================
# PREDEFINED LOGGERS
# ==========================================================

def etl_logger():
    return get_logger("ETL_ENGINE", "etl.log")

def quality_logger():
    return get_logger("QUALITY_ENGINE", "quality.log")

def ml_logger():
    return get_logger("ML_ENGINE", "ml.log")

def airflow_logger():
    return get_logger("AIRFLOW_ENGINE", "airflow.log")

def monitoring_logger():
    return get_logger("MONITORING", "monitoring.log")