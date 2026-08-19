# PURPOSE
#
# Classic Arps decline-curve-analysis (DCA) forecaster — the traditional
# reservoir-engineering method this platform's other 5 models (RF,
# XGBoost, CNN, LSTM, ARIMA) are being compared against. Fits the
# hyperbolic Arps equation directly to each real well's oil rate history:
#
#     q(t) = qi / (1 + b * Di * t) ** (1 / b)      for b > 0 (hyperbolic)
#     q(t) = qi * exp(-Di * t)                     for b = 0 (exponential)
#
# where qi = initial rate, Di = initial nominal decline rate (1/day),
# b = hyperbolic exponent (0 = exponential, 0<b<1 = hyperbolic,
# b=1 = harmonic). Fit via nonlinear least squares (scipy curve_fit) — no
# machine learning involved, this is the industry-standard closed-form
# decline model. There is no "training loss curve" for a curve fit; see
# arps_fit_diagnostics.csv for what this script reports instead
# (R^2 / RMSE of the fit against real history).
#
# The fitted (qi, Di, b) per well are also what the dashboard's Arps
# tuner reads as starting values for the interactive sliders.
#
# INPUT
#   data/processed/ml_features.parquet  (via ml/model_utils.py)
# OUTPUTS
#   ml/output/arps_predictions.csv       (unified schema, backtest + future)
#   ml/output/arps_forecast_metrics.csv  (MAE/RMSE/MAPE/R2 per well, backtest)
#   ml/output/arps_params.csv            (qi, Di, b per well — feeds the tuner)
#   ml/output/arps_fit_diagnostics.csv   (fit R^2/RMSE — NOT a learning curve)
#
# ==========================================================
# FILE: ml/arps_decline.py
# ==========================================================

import logging

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from ml.model_utils import (
    OUTPUT_DIR, TEST_DAYS, N_FORECAST_DAYS,
    load_features, get_well_history, default_forecast_wells, chrono_split,
    compute_metrics, make_rows, save_predictions, save_metrics,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("ARPS_DECLINE")

PRED_FILE = "arps_predictions.csv"
METRICS_FILE = "arps_forecast_metrics.csv"
PARAMS_FILE = OUTPUT_DIR / "arps_params.csv"
DIAG_FILE = OUTPUT_DIR / "arps_fit_diagnostics.csv"


# ==========================================================
# ARPS EQUATION
# ==========================================================

def arps_rate(t, qi, di, b):
    """b is clipped away from exactly 0 to avoid a divide-by-zero in the
    hyperbolic form; b < ~0.001 is visually indistinguishable from pure
    exponential decline anyway."""
    b = np.maximum(b, 1e-4)
    return qi / np.power(1.0 + b * di * t, 1.0 / b)


def fit_arps(t: np.ndarray, q: np.ndarray):
    """Fits qi/Di/b via bounded nonlinear least squares. Returns
    (qi, di, b, success). Bounds: qi in real observed range, Di in
    [1e-5, 0.05] /day, b in [0, 1.5] (0=exponential..1=harmonic, a bit
    beyond 1 allowed since some real wells decline slower than harmonic
    early in life)."""
    qi0 = max(float(q[0]), 1.0)
    p0 = [qi0, 0.003, 0.5]
    bounds = ([1e-3, 1e-6, 0.0], [qi0 * 5 + 10, 0.2, 1.5])
    try:
        popt, _ = curve_fit(arps_rate, t, q, p0=p0, bounds=bounds, maxfev=10000)
        return float(popt[0]), float(popt[1]), float(popt[2]), True
    except Exception as e:
        logger.warning(f"Arps fit failed ({e}) — falling back to a simple exponential estimate")
        # Fallback: crude exponential Di from first/last real rate, b=0
        q_start, q_end = max(q[0], 1e-3), max(q[-1], 1e-3)
        span = max(t[-1] - t[0], 1)
        di = -np.log(q_end / q_start) / span if q_end < q_start else 0.001
        di = float(np.clip(di, 1e-6, 0.2))
        return float(q[0]), di, 0.0, False


# ==========================================================
# MAIN PIPELINE
# ==========================================================

def run_arps_forecast(wells: list = None, test_days: int = TEST_DAYS,
                       n_forecast_days: int = N_FORECAST_DAYS):
    logger.info("====================================")
    logger.info("ARPS DECLINE-CURVE FORECAST STARTED")
    logger.info("====================================")

    df = load_features()
    wells = wells or default_forecast_wells(df)

    all_rows, all_metrics, param_rows, diag_rows = [], [], [], []

    for well_id in wells:
        w = get_well_history(well_id, df)
        w = w[w["oil_bpd"] > 0].reset_index(drop=True)  # decline curves are undefined at q=0
        if len(w) < 60:
            logger.warning(f"skipping {well_id} — only {len(w)} producing days")
            continue

        t_full = (w["report_date"] - w["report_date"].min()).dt.days.values.astype(float)
        q_full = w["oil_bpd"].values.astype(float)

        # ---- backtest: fit on train only, "forecast" the real held-out test dates ----
        train, test = chrono_split(w, test_days)
        if len(train) >= 30 and len(test) >= 5:
            t_train = t_full[: len(train)]
            q_train = q_full[: len(train)]
            qi, di, b, ok = fit_arps(t_train, q_train)
            t_test = t_full[len(train): len(train) + len(test)]
            bt_preds = arps_rate(t_test, qi, di, b)
            metrics = compute_metrics(test["oil_bpd"].values, bt_preds)
            metrics.update({"well_id": well_id, "model_name": "Arps"})
            all_metrics.append(metrics)
            all_rows.append(make_rows(well_id, "Arps", test["report_date"].values,
                                       bt_preds, is_backtest=True))
        else:
            logger.warning(f"skipping backtest for {well_id} — not enough data")

        # ---- future forecast: fit on ALL real data for this well ----
        qi_f, di_f, b_f, ok_f = fit_arps(t_full, q_full)
        fit_preds = arps_rate(t_full, qi_f, di_f, b_f)
        fit_metrics = compute_metrics(q_full, fit_preds)

        last_date = w["report_date"].max()
        t_forecast = t_full[-1] + np.arange(1, n_forecast_days + 1)
        fc_preds = arps_rate(t_forecast, qi_f, di_f, b_f)
        fc_dates = [last_date + pd.Timedelta(days=int(i)) for i in range(1, n_forecast_days + 1)]
        all_rows.append(make_rows(well_id, "Arps", fc_dates, fc_preds, is_backtest=False))

        param_rows.append({
            "well_id": well_id, "qi_bpd": qi_f, "Di_per_day": di_f, "b_exponent": b_f,
            "fit_converged": ok_f, "last_real_date": last_date.date().isoformat(),
            "last_real_rate_bpd": float(q_full[-1]),
        })
        diag_rows.append({
            "well_id": well_id, "fit_r2": fit_metrics["r2"], "fit_rmse": fit_metrics["rmse"],
            "fit_mae": fit_metrics["mae"], "n_points": len(w),
            "note": "Curve fit diagnostic, not an iterative training loss — Arps has no learning curve.",
        })

        logger.info(f"[Arps] {well_id}: qi={qi_f:.1f} bpd, Di={di_f:.5f}/day, b={b_f:.3f}, "
                    f"fit R2={fit_metrics['r2']:.3f}")

    if all_rows:
        save_predictions(pd.concat(all_rows, ignore_index=True), PRED_FILE)
    if all_metrics:
        save_metrics(all_metrics, METRICS_FILE)
    if param_rows:
        pd.DataFrame(param_rows).to_csv(PARAMS_FILE, index=False)
    if diag_rows:
        pd.DataFrame(diag_rows).to_csv(DIAG_FILE, index=False)

    logger.info("====================================")
    logger.info("ARPS DECLINE-CURVE FORECAST COMPLETED")
    logger.info(f"Params saved: {PARAMS_FILE}")
    logger.info("====================================")

    return all_metrics


if __name__ == "__main__":
    run_arps_forecast()
