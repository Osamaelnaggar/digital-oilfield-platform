# PURPOSE

# This is the main production Airflow DAG for the Digital Oilfield Platform.

# It orchestrates the full daily pipeline:

# PIPELINE FLOW
# Email ingestion (simulate field reports arrival)
# ETL Extract (read Excel reports)
# ETL Transform (clean + feature engineering)
# Data Quality Checks (null, duplicate, outliers)
# Validation Summary
# Alerting if failure / low quality
# INDUSTRY ROLE

# This is equivalent to:

# SCADA daily batch pipeline
# Production reporting system
# Enterprise data platform scheduler

# ==========================================================
# FILE: airflow/dags/daily_ingestion_dag.py
# ==========================================================

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

# ==========================================================
# IMPORT PIPELINE MODULES
# ==========================================================

from etl.email_ingestion import ingest_emails
from etl.extract import run_extraction
from etl.transform import run_transformation

from quality.null_check import run_null_check
from quality.duplicate_check import run_duplicate_check
from quality.outlier_check import run_outlier_detection
from quality.validation_report import run_validation_report

from monitoring.failure_handler import handle_failure

# ==========================================================
# DAG CONFIGURATION
# ==========================================================

default_args = {
    "owner": "digital_oilfield_team",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}

dag = DAG(
    dag_id="daily_oilfield_ingestion_pipeline",
    default_args=default_args,
    description="Daily Oilfield ETL + Quality + Monitoring Pipeline",
    schedule_interval="@daily",
    start_date=datetime(2025, 1, 1),
    catchup=False
)

# ==========================================================
# TASK WRAPPERS (with failure handling)
# ==========================================================

@handle_failure(dag_name="OILFIELD_DAILY_DAG")
def task_ingest_emails():
    return ingest_emails()


@handle_failure(dag_name="OILFIELD_DAILY_DAG")
def task_extract():
    return run_extraction()


@handle_failure(dag_name="OILFIELD_DAILY_DAG")
def task_transform():
    return run_transformation()


@handle_failure(dag_name="OILFIELD_DAILY_DAG")
def task_null_check():
    return run_null_check()


@handle_failure(dag_name="OILFIELD_DAILY_DAG")
def task_duplicate_check():
    return run_duplicate_check()


@handle_failure(dag_name="OILFIELD_DAILY_DAG")
def task_outlier_check():
    return run_outlier_detection()


@handle_failure(dag_name="OILFIELD_DAILY_DAG")
def task_validation_report():
    return run_validation_report()

# ==========================================================
# AIRFLOW TASKS
# ==========================================================

ingest_task = PythonOperator(
    task_id="email_ingestion",
    python_callable=task_ingest_emails,
    dag=dag
)

extract_task = PythonOperator(
    task_id="extract_data",
    python_callable=task_extract,
    dag=dag
)

transform_task = PythonOperator(
    task_id="transform_data",
    python_callable=task_transform,
    dag=dag
)

null_task = PythonOperator(
    task_id="null_check",
    python_callable=task_null_check,
    dag=dag
)

duplicate_task = PythonOperator(
    task_id="duplicate_check",
    python_callable=task_duplicate_check,
    dag=dag
)

outlier_task = PythonOperator(
    task_id="outlier_check",
    python_callable=task_outlier_check,
    dag=dag
)

validation_task = PythonOperator(
    task_id="validation_report",
    python_callable=task_validation_report,
    dag=dag
)

# ==========================================================
# DAG WORKFLOW
# ==========================================================

ingest_task >> extract_task >> transform_task

transform_task >> null_task
transform_task >> duplicate_task
transform_task >> outlier_task

[null_task, duplicate_task, outlier_task] >> validation_task