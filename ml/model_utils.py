# PURPOSE
#
# Shared helpers for the six-model oil-forecast comparison
# (Random Forest, XGBoost, Arps decline, ARIMA, CNN, LSTM).
#
# All six models are evaluated the SAME way so the comparison is fair:
#   1. BACKTEST — hold out the last TEST_DAYS of each well's real
#      production as a test set, train on everything before that, predict
#      the held-out dates, and score against the real actuals (MAE, RMSE,
#      MAPE, R2). This is what "Compare the six models" and the metric
#      charts are based on.
#   2. FUTURE FORECAST — retrain on ALL real data for that well, then
#      project N_FORECAST_DAYS beyond the real data's last date. This is
#      what the trend+forecast chart shows beyond the "forecast starts"
#      line. It has no real actuals to score against (the future hasn't
#      happened) — that's why it's kept in a separate is_backtest=False
#      block and never mixed into the accuracy metrics.
#
# All six model scripts import save_predictions()/compute_metrics() from
# here and write to the SAME unified schema, so dashboard/data_access.py
# only needs one loader (load_all_model_forecasts()) to read all of them.
#
# ==========================================================
# FILE: ml/model_utils.py
# ==========================================================

import logging
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FEATURES_FILE = PROJECT_ROOT / "data" / "processed" / "ml_features.parquet"
OUTPUT_DIR = PROJECT_ROOT / "ml" / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_DAYS = 60          # backtest holdout window, per well
N_FORECAST_DAYS = 90    # real-future forecast horizon, per well

UNIFIED_COLUMNS = [
    "well_id", "forecast_date", "model_name", "predicted_oil",
    "prediction_lower", "prediction_upper", "is_backtest",
]

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("MODEL_UTILS")


# ==========================================================
# DATA LOADING
# ==========================================================

def load_features() -> pd.DataFrame:
    if not FEATURES_FILE.exists():
        raise FileNotFoundError(
            f"Missing {FEATURES_FILE} — run ml/feature_engineering.py first."
        )
    df = pd.read_parquet(FEATURES_FILE)
    df["report_date"] = pd.to_datetime(df["report_date"])
    return df.sort_values(["well_id", "report_date"]).reset_index(drop=True)


def get_well_history(well_id: str, df: pd.DataFrame = None) -> pd.DataFrame:
    df = df if df is not None else load_features()
    w = df[df["well_id"] == well_id].sort_values("report_date").reset_index(drop=True)
    if w.empty:
        raise ValueError(
            f"No rows for well_id={well_id!r} — available wells: "
            f"{sorted(df['well_id'].unique())}"
        )
    return w


def default_forecast_wells(df: pd.DataFrame = None, min_rows: int = 200) -> list:
    """Real Volve producers with enough history to backtest + forecast
    meaningfully. Excludes wells with very short/sparse real histories."""
    df = df if df is not None else load_features()
    counts = df.groupby("well_id").size()
    return sorted(counts[counts >= min_rows].index.tolist())


def chrono_split(well_df: pd.DataFrame, test_days: int = TEST_DAYS):
    """Chronological (not random) train/test split — the correct split for
    time series. If a well's real history is too short for the default
    holdout, shrinks the holdout instead of failing."""
    n = len(well_df)
    td = test_days if n > test_days + 30 else max(10, n // 5)
    cutoff = n - td
    return well_df.iloc[:cutoff].copy(), well_df.iloc[cutoff:].copy()


# ==========================================================
# METRICS
# ==========================================================

def compute_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true, y_pred = y_true[mask], y_pred[mask]
    if len(y_true) == 0:
        return {"mae": np.nan, "rmse": np.nan, "mape": np.nan, "r2": np.nan, "n": 0}

    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))

    denom = np.where(y_true == 0, np.nan, y_true)
    mape = float(np.nanmean(np.abs(err / denom)) * 100)

    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan

    return {"mae": mae, "rmse": rmse, "mape": mape, "r2": r2, "n": int(len(y_true))}


# ==========================================================
# UNIFIED PREDICTION ROWS
# ==========================================================

def make_rows(well_id, model_name, dates, predicted, lower=None, upper=None,
              is_backtest: bool = False) -> pd.DataFrame:
    predicted = np.asarray(predicted, dtype=float)
    lower = np.asarray(lower, dtype=float) if lower is not None else predicted * 0.9
    upper = np.asarray(upper, dtype=float) if upper is not None else predicted * 1.1
    return pd.DataFrame({
        "well_id": well_id,
        "forecast_date": pd.to_datetime(list(dates)),
        "model_name": model_name,
        "predicted_oil": predicted,
        "prediction_lower": lower,
        "prediction_upper": upper,
        "is_backtest": bool(is_backtest),
    })


def save_predictions(df_new: pd.DataFrame, filename: str) -> Path:
    """Append/replace into ml/output/<filename>, keyed on
    (well_id, model_name, forecast_date, is_backtest) so re-running a
    model for one well updates just that well's rows."""
    path = OUTPUT_DIR / filename
    df_new = df_new.copy()
    df_new["forecast_date"] = pd.to_datetime(df_new["forecast_date"])

    if path.exists():
        existing = pd.read_csv(path, parse_dates=["forecast_date"])
        key = ["well_id", "model_name", "forecast_date", "is_backtest"]
        new_keys = set(map(tuple, df_new[key].astype(str).values.tolist()))
        existing_keys = existing[key].astype(str).apply(tuple, axis=1)
        existing = existing[~existing_keys.isin(new_keys)]
        out = pd.concat([existing, df_new], ignore_index=True)
    else:
        out = df_new

    out = out.sort_values(["well_id", "model_name", "is_backtest", "forecast_date"])
    out.to_csv(path, index=False)
    return path


def save_metrics(rows: list, filename: str) -> Path:
    path = OUTPUT_DIR / filename
    df_new = pd.DataFrame(rows)
    if path.exists():
        existing = pd.read_csv(path)
        # drop any existing row matching a (well_id, model_name) pair we're
        # about to rewrite, keep everything else
        key_new = set(zip(df_new["well_id"], df_new["model_name"]))
        existing = existing[~existing.apply(lambda r: (r["well_id"], r["model_name"]) in key_new, axis=1)]
        out = pd.concat([existing, df_new], ignore_index=True)
    else:
        out = df_new
    out.to_csv(path, index=False)
    return path


# ==========================================================
# RECURSIVE MULTI-STEP FORECASTING FOR ROW-LEVEL (TREE) MODELS
# ==========================================================
# Random Forest / XGBoost are trained as row-level regressors (predict
# oil_bpd for one day given that day's features). To turn either into a
# genuine N-day-ahead FORECAST — comparable to Arps/ARIMA/CNN/LSTM, which
# are natively sequential — this steps forward one day at a time, feeding
# each prediction back in as next step's lag/rolling features (a standard
# recursive-forecasting approach). Non-laggable operational readings
# (choke size, tubing/casing pressure, gas, water, GOR) are held at their
# last real value for the forecast horizon — a simplifying assumption
# (we have no future choke/pressure schedule to feed it), not fabricated
# history; this is disclosed in the dashboard next to these charts.

TREE_FEATURE_COLS = [
    "gas_mscfd", "water_bpd", "flow_time", "choke_size",
    "tubing_pressure", "casing_pressure", "water_cut", "gor",
    "oil_lag_1", "oil_lag_2", "oil_lag_3", "oil_lag_7",
    "oil_roll_mean_7", "oil_roll_std_7",
    "production_index", "volatility", "stability_score",
    "days_on_prod", "decline_rate_pct", "decline_slope_30_pct",
    "weekday", "month",
]


def recursive_tree_forecast(model, history_df: pd.DataFrame, n_steps: int = None,
                             feature_cols: list = None, target_dates=None) -> tuple:
    """Returns (dates, predictions), stepping `model.predict()` forward
    recursively — each prediction becomes the next step's oil_lag_1 (and
    feeds oil_lag_2/3/7 and the rolling stats a few steps later).

    Two modes:
      - target_dates given (backtest): predicts exactly those dates, in
        order, one row-step at a time — matching how oil_lag_* was
        originally computed (pandas .shift() on row order, not calendar
        distance), so a real gap in the daily series doesn't misalign the
        lag buffer. Lets predictions be scored against real held-out
        actuals at those exact dates.
      - n_steps given, no target_dates (future forecast): predicts n_steps
        consecutive CALENDAR days after history_df's last real date, since
        there's no target series to align to for a genuine future.
    """
    feature_cols = feature_cols or TREE_FEATURE_COLS
    last_row = history_df.iloc[-1]
    oil_hist = list(history_df["oil_bpd"].tail(30).values)  # enough for lag_7 / roll_7
    days_on_prod = int(last_row.get("days_on_prod", len(history_df)))

    if target_dates is not None:
        dates_to_predict = list(pd.to_datetime(pd.Series(list(target_dates))))
    else:
        start = pd.to_datetime(last_row["report_date"])
        dates_to_predict = [start + pd.Timedelta(days=i) for i in range(1, n_steps + 1)]

    dates, preds = [], []
    for cur_date in dates_to_predict:
        recent7 = oil_hist[-7:]
        row = {
            "gas_mscfd": last_row["gas_mscfd"],
            "water_bpd": last_row["water_bpd"],
            "flow_time": last_row["flow_time"],
            "choke_size": last_row["choke_size"],
            "tubing_pressure": last_row["tubing_pressure"],
            "casing_pressure": last_row["casing_pressure"],
            "water_cut": last_row["water_cut"],
            "gor": last_row["gor"],
            "oil_lag_1": oil_hist[-1],
            "oil_lag_2": oil_hist[-2] if len(oil_hist) >= 2 else oil_hist[-1],
            "oil_lag_3": oil_hist[-3] if len(oil_hist) >= 3 else oil_hist[-1],
            "oil_lag_7": oil_hist[-7] if len(oil_hist) >= 7 else oil_hist[0],
            "oil_roll_mean_7": float(np.mean(recent7)),
            "oil_roll_std_7": float(np.std(recent7)) if len(recent7) > 1 else 0.0,
            "weekday": cur_date.weekday(),
            "month": cur_date.month,
        }
        row["production_index"] = row["oil_lag_1"] / (row["flow_time"] + 1e-6)
        row["volatility"] = row["oil_roll_std_7"] / (row["oil_roll_mean_7"] + 1e-6)
        row["stability_score"] = 1.0 / (row["volatility"] + 1e-6)

        days_on_prod += 1
        row["days_on_prod"] = days_on_prod
        # decline_rate_pct / decline_slope_30_pct for THIS step reflect the
        # trend through the most recent KNOWN (real or previously
        # predicted) value — i.e. "yesterday's" decline dynamics, matching
        # how these columns are shift(1)'d in feature_engineering.py.
        if len(oil_hist) >= 2 and oil_hist[-2] not in (0, None):
            row["decline_rate_pct"] = (oil_hist[-1] - oil_hist[-2]) / oil_hist[-2] * 100
        else:
            row["decline_rate_pct"] = 0.0
        window = oil_hist[-30:]
        if len(window) >= 10:
            y = np.log(np.clip(window, 1e-6, None))
            x = np.arange(len(y))
            row["decline_slope_30_pct"] = float(np.polyfit(x, y, 1)[0]) * 100
        else:
            row["decline_slope_30_pct"] = 0.0

        X = pd.DataFrame([row])[feature_cols]
        pred = float(model.predict(X)[0])
        pred = max(pred, 0.0)

        dates.append(cur_date)
        preds.append(pred)
        oil_hist.append(pred)

    return dates, preds


# ==========================================================
# GENERIC PER-WELL PIPELINE FOR ROW-LEVEL (TREE) MODELS
# ==========================================================
# Shared by ml/random_forest.py and ml/xgboost_model.py's new
# run_forecast_pipeline() — trains + backtests + forecasts each real well
# the same way so their outputs are directly comparable to Arps/ARIMA/
# CNN/LSTM in the Model Comparison tab.

def run_tree_model_pipeline(model_name: str, build_model_fn, feature_cols: list = None,
                             df: pd.DataFrame = None, wells: list = None,
                             pred_filename: str = None, metrics_filename: str = None,
                             test_days: int = TEST_DAYS, n_forecast_days: int = N_FORECAST_DAYS):
    feature_cols = feature_cols or TREE_FEATURE_COLS
    df = df if df is not None else load_features()
    wells = wells or default_forecast_wells(df)

    pred_filename = pred_filename or f"{model_name.lower()}_forecast_predictions.csv"
    metrics_filename = metrics_filename or f"{model_name.lower()}_forecast_metrics.csv"

    all_rows, all_metrics = [], []

    for well_id in wells:
        w = get_well_history(well_id, df).dropna(subset=feature_cols + ["oil_bpd"])
        if len(w) < 100:
            logger.warning(f"[{model_name}] skipping {well_id} — only {len(w)} usable rows")
            continue

        train, test = chrono_split(w, test_days)
        if len(train) < 50 or len(test) < 5:
            logger.warning(f"[{model_name}] skipping {well_id} — not enough data to backtest")
            continue

        # ---- backtest: train on history before cutoff, predict the held-out dates ----
        bt_model = build_model_fn()
        bt_model.fit(train[feature_cols], train["oil_bpd"])
        _, bt_preds = recursive_tree_forecast(
            bt_model, train, feature_cols=feature_cols, target_dates=test["report_date"].values
        )
        metrics = compute_metrics(test["oil_bpd"].values, bt_preds)
        metrics.update({"well_id": well_id, "model_name": model_name})
        all_metrics.append(metrics)
        all_rows.append(make_rows(well_id, model_name, test["report_date"].values,
                                   bt_preds, is_backtest=True))

        # ---- future forecast: retrain on all real data for this well ----
        fc_model = build_model_fn()
        fc_model.fit(w[feature_cols], w["oil_bpd"])
        fc_dates, fc_preds = recursive_tree_forecast(
            fc_model, w, n_steps=n_forecast_days, feature_cols=feature_cols
        )
        all_rows.append(make_rows(well_id, model_name, fc_dates, fc_preds, is_backtest=False))

        logger.info(f"[{model_name}] {well_id}: backtest RMSE={metrics['rmse']:.2f}, "
                    f"MAPE={metrics['mape']:.1f}%")

    if all_rows:
        save_predictions(pd.concat(all_rows, ignore_index=True), pred_filename)
    if all_metrics:
        save_metrics(all_metrics, metrics_filename)

    return all_metrics


# ==========================================================
# LEARNING CURVE (bias/variance diagnostic — training set size vs score)
# ==========================================================

def compute_and_save_learning_curve(model_name: str, build_model_fn, X, y,
                                     filename: str = None, cv: int = 3):
    from sklearn.model_selection import learning_curve as _learning_curve

    filename = filename or f"{model_name.lower()}_learning_curve.csv"
    # n_jobs=1 here on purpose: the estimators themselves (RF/XGBoost) already
    # parallelize internally (n_jobs=-1 in their own constructor) — nesting
    # joblib parallelism at both levels oversubscribes CPUs and is much
    # slower in practice than either alone.
    train_sizes, train_scores, val_scores = _learning_curve(
        build_model_fn(), X, y, cv=cv, scoring="neg_root_mean_squared_error",
        train_sizes=np.linspace(0.1, 1.0, 6), n_jobs=1,
    )
    out = pd.DataFrame({
        "model_name": model_name,
        "train_size": train_sizes,
        "train_rmse_mean": -train_scores.mean(axis=1),
        "train_rmse_std": train_scores.std(axis=1),
        "val_rmse_mean": -val_scores.mean(axis=1),
        "val_rmse_std": val_scores.std(axis=1),
    })
    out.to_csv(OUTPUT_DIR / filename, index=False)
    logger.info(f"[{model_name}] learning curve saved: {OUTPUT_DIR / filename}")
    return out


# ==========================================================
# WINDOWED-SEQUENCE HELPERS FOR DEEP LEARNING MODELS (CNN / LSTM)
# ==========================================================
# Shared by ml/cnn_forecast.py and ml/lstm_forecast.py so both use the
# exact same windowing / recursive-forecasting logic and are genuinely
# comparable to each other (and, via the same backtest methodology, to
# the other 4 models).

def create_windowed_sequences(scaled_series: np.ndarray, window_size: int = 10):
    X, y = [], []
    for i in range(len(scaled_series) - window_size):
        X.append(scaled_series[i:i + window_size])
        y.append(scaled_series[i + window_size])
    return np.array(X), np.array(y)


def recursive_seq_forecast(model, scaler, last_window: np.ndarray, n_steps: int,
                            window_size: int = 10) -> np.ndarray:
    """last_window: the most recent `window_size` SCALED oil_bpd values.
    Returns n_steps predictions in ORIGINAL (inverse-scaled) units."""
    current_window = last_window.reshape(1, window_size, 1)
    preds = []
    for _ in range(n_steps):
        pred = float(model.predict(current_window, verbose=0)[0][0])
        preds.append(pred)
        new_window = np.append(current_window[0][1:], [[pred]], axis=0)
        current_window = new_window.reshape(1, window_size, 1)
    preds = scaler.inverse_transform(np.array(preds).reshape(-1, 1)).flatten()
    return np.clip(preds, 0, None)
