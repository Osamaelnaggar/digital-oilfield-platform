# PURPOSE
#
# Classical statistical time-series forecaster (ARIMA) for real Volve oil
# production, per well — one of the six models compared in the dashboard's
# Model Comparison tab. Unlike RF/XGBoost/CNN/LSTM (feature-driven, this
# platform's own engineered columns), ARIMA forecasts oil_bpd from its own
# past values alone (autoregression + differencing + moving average) —
# the traditional statistical baseline decline forecasters are judged
# against in reservoir engineering practice.
#
# Order (p, d, q) is chosen per well by a small AIC grid search (no
# pmdarima dependency — plain statsmodels + a manual grid), since the
# "best" order genuinely differs well to well. The grid search itself
# doubles as ARIMA's answer to a "learning curve": ml/output/
# arima_order_selection.csv shows AIC across every candidate order tried,
# analogous to a hyperparameter sweep (ARIMA is fit in closed form via
# MLE, not iteratively trained epoch-by-epoch, so there's no loss-per-
# epoch curve the way there is for CNN/LSTM).
#
# INPUT
#   data/processed/ml_features.parquet  (via ml/model_utils.py)
# OUTPUTS
#   ml/output/arima_predictions.csv          (unified schema, backtest + future)
#   ml/output/arima_forecast_metrics.csv     (MAE/RMSE/MAPE/R2 per well, backtest)
#   ml/output/arima_order_selection.csv      (AIC per (p,d,q) tried per well)
#
# ==========================================================
# FILE: ml/arima_model.py
# ==========================================================

import logging
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from ml.model_utils import (
    OUTPUT_DIR, TEST_DAYS, N_FORECAST_DAYS,
    load_features, get_well_history, default_forecast_wells, chrono_split,
    compute_metrics, make_rows, save_predictions, save_metrics,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("ARIMA_MODEL")
warnings.filterwarnings("ignore")  # statsmodels is chatty about convergence on short/flat series

PRED_FILE = "arima_predictions.csv"
METRICS_FILE = "arima_forecast_metrics.csv"

P_RANGE = range(0, 3)
D_RANGE = range(0, 2)
Q_RANGE = range(0, 3)


def select_order(series: pd.Series, well_id: str) -> tuple:
    """Small AIC grid search over (p,d,q). Returns (best_order, results_df)."""
    results = []
    best_order, best_aic = (1, 1, 1), np.inf
    for p in P_RANGE:
        for d in D_RANGE:
            for q in Q_RANGE:
                if p == 0 and q == 0:
                    continue
                try:
                    fit = ARIMA(series, order=(p, d, q)).fit()
                    aic = float(fit.aic)
                except Exception:
                    aic = np.nan
                results.append({"well_id": well_id, "p": p, "d": d, "q": q, "aic": aic})
                if np.isfinite(aic) and aic < best_aic:
                    best_aic, best_order = aic, (p, d, q)
    return best_order, pd.DataFrame(results)


def run_arima_forecast(wells: list = None, test_days: int = TEST_DAYS,
                        n_forecast_days: int = N_FORECAST_DAYS):
    logger.info("====================================")
    logger.info("ARIMA FORECAST STARTED")
    logger.info("====================================")

    df = load_features()
    wells = wells or default_forecast_wells(df)

    all_rows, all_metrics, order_rows = [], [], []

    for well_id in wells:
        w = get_well_history(well_id, df)
        if len(w) < 100:
            logger.warning(f"skipping {well_id} — only {len(w)} rows")
            continue

        train, test = chrono_split(w, test_days)
        if len(train) < 60 or len(test) < 5:
            logger.warning(f"skipping backtest for {well_id} — not enough data")
            continue

        # ---- order selection on the TRAIN portion (avoids peeking at test) ----
        best_order, order_df = select_order(train["oil_bpd"].reset_index(drop=True), well_id)
        order_rows.append(order_df)
        logger.info(f"[ARIMA] {well_id}: selected order {best_order}")

        # ---- backtest ----
        try:
            bt_fit = ARIMA(train["oil_bpd"].values, order=best_order).fit()
            bt_forecast = bt_fit.get_forecast(steps=len(test))
            bt_preds = np.clip(bt_forecast.predicted_mean, 0, None)
            ci = bt_forecast.conf_int(alpha=0.20)
            bt_lo = np.clip(ci[:, 0], 0, None)
            bt_hi = np.clip(ci[:, 1], 0, None)
        except Exception as e:
            logger.warning(f"[ARIMA] {well_id} backtest fit failed ({e}) — skipping")
            continue

        metrics = compute_metrics(test["oil_bpd"].values, bt_preds)
        metrics.update({"well_id": well_id, "model_name": "ARIMA", "order": str(best_order)})
        all_metrics.append(metrics)
        all_rows.append(make_rows(well_id, "ARIMA", test["report_date"].values,
                                   bt_preds, lower=bt_lo, upper=bt_hi, is_backtest=True))

        # ---- future forecast: refit on ALL real data for this well ----
        try:
            full_fit = ARIMA(w["oil_bpd"].values, order=best_order).fit()
            fc = full_fit.get_forecast(steps=n_forecast_days)
            fc_preds = np.clip(fc.predicted_mean, 0, None)
            fc_ci = fc.conf_int(alpha=0.20)
            fc_lo = np.clip(fc_ci[:, 0], 0, None)
            fc_hi = np.clip(fc_ci[:, 1], 0, None)
            last_date = w["report_date"].max()
            fc_dates = [last_date + pd.Timedelta(days=i) for i in range(1, n_forecast_days + 1)]
            all_rows.append(make_rows(well_id, "ARIMA", fc_dates, fc_preds,
                                       lower=fc_lo, upper=fc_hi, is_backtest=False))
        except Exception as e:
            logger.warning(f"[ARIMA] {well_id} future forecast failed ({e})")

        logger.info(f"[ARIMA] {well_id}: backtest RMSE={metrics['rmse']:.2f}, "
                    f"MAPE={metrics['mape']:.1f}%")

    if all_rows:
        save_predictions(pd.concat(all_rows, ignore_index=True), PRED_FILE)
    if all_metrics:
        save_metrics(all_metrics, METRICS_FILE)
    if order_rows:
        pd.concat(order_rows, ignore_index=True).to_csv(
            OUTPUT_DIR / "arima_order_selection.csv", index=False)

    logger.info("====================================")
    logger.info("ARIMA FORECAST COMPLETED")
    logger.info("====================================")

    return all_metrics


if __name__ == "__main__":
    run_arima_forecast()
