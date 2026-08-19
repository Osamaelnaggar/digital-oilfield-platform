# PURPOSE

# This is the Machine Learning production DAG for the Digital Oilfield Platform.

# It automates:

# ML Pipeline Steps
# Load cleaned production data
# Feature engineering
# Train models (Random Forest + XGBoost)
# Generate forecasts (oil production)
# Save results to PostgreSQL
# Trigger alerts on abnormal decline
# INDUSTRY ROLE

# This is equivalent to:

# Reservoir forecasting system
# Production optimization engine
# AI-driven field surveillance system
# Predictive maintenance layer

# ==========================================================
# FILE: airflow/dags/forecasting_dag.py
# ==========================================================

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

# ==========================================================
# ML MODULES
# ==========================================================

from ml.feature_engineering import run_feature_engineering
from ml.random_forest import train_random_forest, run_forecast_pipeline as rf_forecast_pipeline, run_learning_curve as rf_learning_curve
from ml.xgboost_model import train_xgboost_model, run_forecast_pipeline as xgb_forecast_pipeline, run_learning_curve as xgb_learning_curve
from ml.arps_decline import run_arps_forecast
from ml.arima_model import run_arima_forecast
from ml.rnn_forecast import run_rnn_forecast
from ml.compare_models import run_comparison, run_six_model_comparison
from ml.lstm_forecast import run_lstm_forecast, run_lstm_backtest_and_learning_curve

from monitoring.failure_handler import handle_failure
from monitoring.email_alert import alert_data_quality

# ==========================================================
# DAG CONFIGURATION
# ==========================================================

default_args = {
    "owner": "ml_team",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

dag = DAG(
    dag_id="oilfield_forecasting_pipeline",
    default_args=default_args,
    description="ML Forecasting Pipeline for Oil Production",
    schedule_interval="@daily",
    start_date=datetime(2025, 1, 1),
    catchup=False
)

# ==========================================================
# WRAPPED TASKS
# ==========================================================

@handle_failure(dag_name="FORECASTING_DAG")
def task_feature_engineering():
    return run_feature_engineering()


@handle_failure(dag_name="FORECASTING_DAG")
def task_rf():
    # train_random_forest(): existing global row-level accuracy model
    # (unchanged behavior). run_forecast_pipeline()/run_learning_curve():
    # NEW per-well backtest + future forecast + learning curve, added for
    # the Model Comparison tab's six-model comparison — see
    # ml/random_forest.py and ml/model_utils.py.
    result = train_random_forest()
    rf_forecast_pipeline()
    rf_learning_curve()
    return result


@handle_failure(dag_name="FORECASTING_DAG")
def task_xgb():
    result = train_xgboost_model()
    xgb_forecast_pipeline()
    xgb_learning_curve()
    return result


@handle_failure(dag_name="FORECASTING_DAG")
def task_arps():
    return run_arps_forecast()


@handle_failure(dag_name="FORECASTING_DAG")
def task_arima():
    return run_arima_forecast()


@handle_failure(dag_name="FORECASTING_DAG")
def task_rnn():
    return run_rnn_forecast()


@handle_failure(dag_name="FORECASTING_DAG")
def task_compare():
    # Old 2-model (RF vs XGBoost) governance report, kept as-is, plus the
    # new 6-model (RF, XGBoost, Arps, ARIMA, RNN, LSTM) comparison that
    # feeds the dashboard's Model Comparison tab. Runs LAST, after every
    # model task (including LSTM) has written its backtest metrics.
    run_comparison()
    return run_six_model_comparison()


@handle_failure(dag_name="FORECASTING_DAG")
def task_lstm():
    # run_lstm_forecast() already writes to Postgres (+ the dashboard's CSV
    # fallback) internally — see ml/lstm_forecast.py. A previous version of
    # this function was defined twice (the second definition silently
    # shadowed this one) and called write_forecast_to_postgres a second
    # time by hand with a hardcoded "WELL_001" well_id — a synthetic-only
    # ID that doesn't exist in the real Volve data — causing a duplicate
    # write under the wrong well on every DAG run. Removed.
    result = run_lstm_forecast(run_id="AIRFLOW_RUN")
    # NEW: per-well backtest + real training-loss learning curve, added
    # for the Model Comparison tab's six-model comparison.
    run_lstm_backtest_and_learning_curve()
    return result

# ==========================================================
# AIRFLOW TASKS
# ==========================================================

feature_task = PythonOperator(
    task_id="feature_engineering",
    python_callable=task_feature_engineering,
    dag=dag
)

rf_task = PythonOperator(
    task_id="random_forest_training",
    python_callable=task_rf,
    dag=dag
)

xgb_task = PythonOperator(
    task_id="xgboost_training",
    python_callable=task_xgb,
    dag=dag
)

arps_task = PythonOperator(
    task_id="arps_decline_forecast",
    python_callable=task_arps,
    dag=dag
)

arima_task = PythonOperator(
    task_id="arima_forecast",
    python_callable=task_arima,
    dag=dag
)

rnn_task = PythonOperator(
    task_id="rnn_forecast",
    python_callable=task_rnn,
    dag=dag
)

lstm_task = PythonOperator(
    task_id="lstm_forecasting",
    python_callable=task_lstm,
    dag=dag
)

compare_task = PythonOperator(
    task_id="model_comparison",
    python_callable=task_compare,
    dag=dag
)

# ==========================================================
# DAG DEPENDENCIES
# ==========================================================
# All six models train off the same feature_task output, in parallel.
# compare_task runs LAST, once every model (including LSTM) has written
# its backtest metrics — the six-model comparison needs all of them.

feature_task >> [rf_task, xgb_task, arps_task, arima_task, rnn_task, lstm_task] >> compare_task