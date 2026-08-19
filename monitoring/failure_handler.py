# PURPOSE

# This module is the enterprise resilience layer of the Digital Oilfield Platform.

# It ensures pipelines:

# Fail safely
# Retry intelligently
# Log everything
# Trigger alerts automatically
# Prevent silent data corruption

# This is equivalent to a production incident management layer in real oil & gas digital systems.

# WHAT THIS HANDLES
# Failure Types
# ETL extraction failures
# Transformation errors
# Database connection issues
# Missing files
# Data corruption / schema mismatch
# Actions
# Retry mechanism (configurable)
# Logging to monitoring system
# Trigger email alerts
# Graceful stop or fallback mode

# ==========================================================
# FILE: monitoring/failure_handler.py
# ==========================================================

import time
import traceback
from functools import wraps
from monitoring.logger import etl_logger
from monitoring.email_alert import (
    alert_etl_failure
)

# ==========================================================
# LOGGER
# ==========================================================

logger = etl_logger()

# ==========================================================
# RETRY CONFIGURATION
# ==========================================================

DEFAULT_RETRIES = 3
DEFAULT_DELAY = 5  # seconds

# ==========================================================
# FAILURE HANDLER DECORATOR
# ==========================================================

def handle_failure(
    dag_name: str = "UNKNOWN_DAG",
    retries: int = DEFAULT_RETRIES,
    delay: int = DEFAULT_DELAY
):

    """
    Enterprise-grade failure handler with:
    - retries
    - logging
    - email alerts
    """

    def decorator(func):

        @wraps(func)
        def wrapper(*args, **kwargs):

            attempt = 0

            while attempt < retries:

                try:

                    logger.info(
                        f"[{dag_name}] Running: {func.__name__} "
                        f"(Attempt {attempt + 1})"
                    )

                    result = func(*args, **kwargs)

                    logger.info(
                        f"[{dag_name}] SUCCESS: {func.__name__}"
                    )

                    return result

                except Exception as e:

                    attempt += 1

                    error_msg = str(e)
                    stack_trace = traceback.format_exc()

                    logger.error(
                        f"[{dag_name}] ERROR in {func.__name__}: "
                        f"{error_msg}"
                    )

                    logger.error(stack_trace)

                    # Send alert only on final failure
                    if attempt == retries:

                        logger.critical(
                            f"[{dag_name}] FINAL FAILURE: "
                            f"{func.__name__}"
                        )

                        alert_etl_failure(
                            dag_name=dag_name,
                            error=error_msg
                        )

                        raise

                    else:

                        logger.warning(
                            f"[{dag_name}] Retry {attempt}/{retries} "
                            f"after failure"
                        )

                        time.sleep(delay)

        return wrapper

    return decorator

# ==========================================================
# SAFE EXECUTION WRAPPER (NO RETRY)
# ==========================================================

def safe_execute(func, dag_name="SAFE_EXEC"):

    try:

        logger.info(f"[{dag_name}] Executing {func.__name__}")

        return func()

    except Exception as e:

        logger.error(
            f"[{dag_name}] Failure in {func.__name__}: {str(e)}"
        )

        alert_etl_failure(dag_name, str(e))

        return None