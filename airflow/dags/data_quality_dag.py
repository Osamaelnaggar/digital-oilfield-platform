# PURPOSE

# This DAG is a dedicated governance pipeline for:

# Data quality monitoring
# Trend tracking
# Historical degradation detection
# KPI reporting for management

# ==========================================================
# FILE: airflow/dags/data_quality_dag.py
# ==========================================================
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

from monitoring.failure_handler import handle_failure

# ==========================================================
# QUALITY MODULES
# ==========================================================

@handle_failure(dag_name="DATA_QUALITY_DAG")
def task_null_check():
    from quality.null_check import run_null_check
    return run_null_check()


@handle_failure(dag_name="DATA_QUALITY_DAG")
def task_duplicate_check():
    from quality.duplicate_check import run_duplicate_check
    return run_duplicate_check()


@handle_failure(dag_name="DATA_QUALITY_DAG")
def task_outlier_check():
    from quality.outlier_check import run_outlier_detection
    return run_outlier_detection()


@handle_failure(dag_name="DATA_QUALITY_DAG")
def task_validation_report():
    from quality.validation_report import run_validation_report
    return run_validation_report()

# ==========================================================
# DAG CONFIGURATION
# ==========================================================

default_args = {
    "owner": "data_governance_team",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=3),
}

dag = DAG(
    dag_id="oilfield_data_quality_pipeline",
    default_args=default_args,
    description="Enterprise Data Quality Governance DAG",
    schedule_interval="@daily",
    start_date=datetime(2025, 1, 1),
    catchup=False
)

# ==========================================================
# AIRFLOW TASKS
# ==========================================================

null_task = PythonOperator(
    task_id="null_check",
    python_callable=task_null_check,
    dag=dag
)

dup_task = PythonOperator(
    task_id="duplicate_check",
    python_callable=task_duplicate_check,
    dag=dag
)

outlier_task = PythonOperator(
    task_id="outlier_check",
    python_callable=task_outlier_check,
    dag=dag
)

report_task = PythonOperator(
    task_id="validation_report",
    python_callable=task_validation_report,
    dag=dag
)

# ==========================================================
# DAG FLOW
# ==========================================================

null_task >> dup_task >> outlier_task >> report_task