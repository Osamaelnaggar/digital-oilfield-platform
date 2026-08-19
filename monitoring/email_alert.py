# PURPOSE

# This module implements the enterprise alerting system for the Digital Oilfield Platform.

# It sends automated email notifications for:

# Alerts Covered
# ETL pipeline failures
# Data quality degradation
# Missing or delayed production reports
# Outlier spikes in production
# Airflow task failures
# HOW IT WORKS (INDUSTRY VIEW)

# This simulates:

# SCADA alarm system
# Data platform alerting (PagerDuty-style simplified)
# Oilfield operations notification system
# INPUT

# Uses environment variables from .env:

# SMTP_SERVER
# SMTP_PORT
# EMAIL_SENDER
# EMAIL_PASSWORD
# EMAIL_RECEIVER

# ==========================================================
# FILE: monitoring/email_alert.py
# ==========================================================

import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
import os
from pathlib import Path

# ==========================================================
# LOAD ENV VARIABLES (simple fallback)
# ==========================================================

SMTP_SERVER = os.getenv("SMTP_SERVER", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", 587))

EMAIL_SENDER = os.getenv("EMAIL_SENDER", "digitaloilfield@gmail.com")
EMAIL_PASSWORD = os.getenv("EMAIL_PASSWORD", "password")
EMAIL_RECEIVER = os.getenv("EMAIL_RECEIVER", "admin@company.com")

# ==========================================================
# EMAIL SENDER ENGINE
# ==========================================================

def send_email(subject: str, message: str):

    try:

        msg = MIMEMultipart()
        msg["From"] = EMAIL_SENDER
        msg["To"] = EMAIL_RECEIVER
        msg["Subject"] = subject

        body = f"""
        DIGITAL OILFIELD ALERT SYSTEM

        Timestamp: {datetime.now()}

        --------------------------------------
        {message}
        --------------------------------------

        This is an automated notification.
        """

        msg.attach(MIMEText(body, "plain"))

        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()

        server.login(EMAIL_SENDER, EMAIL_PASSWORD)

        server.send_message(msg)

        server.quit()

        print(f"[ALERT SENT] {subject}")

        return True

    except Exception as e:

        print(f"[EMAIL ERROR] {str(e)}")

        return False

# ==========================================================
# ALERT TYPES
# ==========================================================

def alert_etl_failure(dag_name: str, error: str):

    subject = f"[ETL FAILURE] {dag_name}"

    message = f"""
    DAG: {dag_name}
    Status: FAILED
    Error: {error}
    """

    return send_email(subject, message)


def alert_data_quality(score: float):

    severity = "LOW"

    if score < 70:
        severity = "CRITICAL"
    elif score < 85:
        severity = "WARNING"

    subject = f"[DATA QUALITY ALERT] Score: {score} ({severity})"

    message = f"""
    Data Quality Score: {score}
    Severity: {severity}

    Please review validation reports.
    """

    return send_email(subject, message)


def alert_outlier_detected(count: int):

    subject = "[PRODUCTION ANOMALY DETECTED]"

    message = f"""
    Outlier Count: {count}

    Possible causes:
    - Well shut-in
    - Equipment failure
    - Sensor issue
    """

    return send_email(subject, message)


def alert_missing_file(file_name: str):

    subject = "[MISSING PRODUCTION FILE]"

    message = f"""
    Missing File: {file_name}

    Action Required:
    - Check field data acquisition system
    - Verify email ingestion pipeline
    """

    return send_email(subject, message)

# ==========================================================
# TEST RUN
# ==========================================================

if __name__ == "__main__":

    send_email(
        "Test Alert",
        "Digital Oilfield alert system is working correctly."
    )