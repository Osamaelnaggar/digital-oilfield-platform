import logging
from datetime import datetime, timedelta

import pandas as pd
from sqlalchemy import create_engine

DB_URL = "postgresql+psycopg2://oilfield:oilfield123@postgres:5432/digital_oilfield"
engine = create_engine(DB_URL)

logger = logging.getLogger("FORECAST_WRITER")


def write_forecast_to_postgres(df, model_name, well_id, run_id, base_date=None):
    """Writes forecast rows into the forecast_results table.

    base_date: the date forecast_step=1 corresponds to. Defaults to today
    (UTC) if not given — but for a real well whose actual production
    history ends years in the past (Volve's real data ends 2016-12-01),
    that leaves a multi-year gap between the actuals line and the forecast
    line in the dashboard. Callers forecasting from historical data should
    pass the well's real last production date + 1 day instead. See
    lstm_forecast.run_lstm_forecast(), which does this.

    If PostgreSQL isn't reachable (e.g. running this script outside Docker,
    or during local retraining/validation), this logs a warning and returns
    instead of raising — the caller's local CSV output is unaffected either
    way, since that's written before this is called.
    """
    rows = []

    base_date = base_date or datetime.utcnow().date()

    for i, row in df.iterrows():

        rows.append({
            "forecast_step": i + 1,
            "forecast_date": base_date + timedelta(days=i),
            "predicted_oil": float(row["predicted_oil_bpd"]),
            "prediction_lower": float(row["predicted_oil_bpd"]) * 0.9,
            "prediction_upper": float(row["predicted_oil_bpd"]) * 1.1,
            "model_name": model_name,
            "well_id": well_id,
            "run_id": str(run_id),
            "created_at": datetime.utcnow()
        })

    df_to_save = pd.DataFrame(rows)

    try:
        df_to_save.to_sql(
            "forecast_results",
            engine,
            if_exists="append",
            index=False
        )
    except Exception as e:
        logger.warning(f"Could not write forecast_results to PostgreSQL ({e}). "
                        "The local CSV (data/predictions/lstm_predictions.csv, mirrored to "
                        "ml/output/lstm_predictions.csv for the dashboard's CSV fallback) was "
                        "already saved regardless.")
