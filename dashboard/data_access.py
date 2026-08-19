"""
dashboard/data_access.py

Digital Oilfield Platform — Capstone extension
Shared data-access layer for the Streamlit dashboard.

Pattern: try PostgreSQL first (the real pipeline output); fall back to the
raw CSV/parquet files on disk if the database isn't reachable, so the
dashboard still works for a demo or a laptop with no Docker running.

--------------------------------------------------------------------------
Real data vs. synthetic (Volve North Sea data swap)
--------------------------------------------------------------------------
This platform used to run entirely on fabricated data (synthetic wells
across 5 fictional fields). It now runs on Equinor's real, public Volve
field dataset — one real field ("VOLVE"), 7 real production/injection
wellbores, plus 3 real logged wellbores (15/9-19's sidetracks A/BT2/SR)
that have LAS/DLIS logs but no production history in this dataset.

What's REAL: daily/monthly production volumes, downhole/wellhead pressure
& temperature (converted Sm3->bbl/Mscf and bar->psi — unit conversion only,
not fabricated), petrophysical LAS logs, DLIS raw wireline/MWD/mud logs,
lithofacies (derived directly from the real CPI SAND_FLAG/CARB_FLAG/
COAL_FLAG interpretation flags — not an ML prediction).

What's SYNTHETIC (clearly flagged wherever it's used): per-well map
coordinates — only the field center (58.4443N, 1.8909E) is real public
data, individual well offsets are fabricated for map plotting since no
per-well surface coordinates exist anywhere in the supplied data.

What's UNAVAILABLE and left EMPTY rather than fabricated: operational
events/interventions, PVT samples, wellbore trajectory/casing detail. No
real source for these was supplied, so load_events()/load_pvt() return
empty frames instead of inventing plausible-looking rows.
"""

import configparser
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).parent.parent
INTEGRATION_DIR = PROJECT_ROOT / "integration"
ML_DIR = PROJECT_ROOT / "ml"
DATA_DIR = PROJECT_ROOT / "data"
VOLVE_DIR = PROJECT_ROOT / "Volove Data North Sea"  # real Volve source data (LAS/DLIS/production)


@st.cache_resource
def get_ollama_url():
    """Resolve the Ollama endpoint the same way get_engine() resolves Postgres:
    prefer the Docker service name 'ollama' (used when the dashboard itself
    runs inside Docker, see docker/docker-compose.yml), fall back to
    localhost for a bare `streamlit run` on a laptop with `ollama serve`
    running locally."""
    import socket
    host = "ollama"
    try:
        socket.gethostbyname(host)
    except socket.gaierror:
        host = "localhost"
    return f"http://{host}:11434"


@st.cache_resource
def get_engine():
    """Returns a SQLAlchemy engine, or None if PostgreSQL isn't reachable."""
    try:
        from sqlalchemy import create_engine, text
        cfg = configparser.ConfigParser()
        cfg.read(PROJECT_ROOT / "config" / "database.ini")
        p = cfg["postgresql"] if cfg.has_section("postgresql") else {}
        host = p.get("host", "localhost")
        # database.ini defaults to the Docker service name "postgres"; when the
        # dashboard runs outside Docker (e.g. `streamlit run` on a laptop),
        # that hostname won't resolve — fall back to localhost automatically.
        import socket
        try:
            socket.gethostbyname(host)
        except socket.gaierror:
            host = "localhost"
        user = p.get("user", "oilfield")
        pw = p.get("password", "oilfield123")
        db = p.get("database", "digital_oilfield")
        port = p.get("port", "5432")
        engine = create_engine(f"postgresql+psycopg2://{user}:{pw}@{host}:{port}/{db}",
                                pool_pre_ping=True, connect_args={"connect_timeout": 3})
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return engine
    except Exception:
        return None


def _db_or_csv(query: str, table_key: str, csv_loader, parse_dates=None):
    """Shared helper: try the DB query, else run csv_loader()."""
    engine = get_engine()
    if engine is not None:
        try:
            df = pd.read_sql(query, engine, parse_dates=parse_dates)
            if len(df):
                return df, "database"
        except Exception:
            pass
    return csv_loader(), "csv (offline fallback)"


@st.cache_data(ttl=300)
def load_wells_master():
    """The 10-row real wells master: 7 production/injection wellbores from
    the Volve production data, plus 3 logged-only wellbores (15/9-19's
    sidetracks). field/latitude/longitude/depth_m/status/source_systems —
    see digital_oilfield_well_id_fix/ history and the Volve data-swap notes
    at the top of this file for how lat/lon were derived."""
    def from_csv():
        f = INTEGRATION_DIR / "output" / "wells_master_unified.csv"
        if f.exists():
            return pd.read_csv(f)
        return pd.read_csv(INTEGRATION_DIR / "well_reference.csv").rename(
            columns={"type": "well_type"})
    return _db_or_csv("SELECT * FROM wells_master_unified", "wells_master_unified", from_csv)


@st.cache_data(ttl=300)
def load_production():
    """Real Volve daily production — the platform's ONLY production feed
    now (the old synthetic multi-field/multi-source setup was fully
    replaced, not merged with). Normalizes DB-column-names (report_date/
    oil_bpd/... — from etl/load.py's production_daily table) and
    CSV-column-names (date/oil/... — from integration/daily_production.csv)
    onto the SAME target schema right here, so nothing downstream needs to
    know or care which source it came from.

    (A previous version of this file left that renaming to app.py, and two
    different sources' leftover raw column names collided into duplicate
    "date"/"oil" columns — InvalidIndexError. Normalizing both branches to
    one schema in one place, before anything else touches the frame, avoids
    that class of bug entirely.)
    """
    def from_csv():
        f = INTEGRATION_DIR / "daily_production.csv"
        if not f.exists():
            return pd.DataFrame()
        return pd.read_csv(f, parse_dates=["date"])

    df, source = _db_or_csv("SELECT * FROM production_daily", "production_daily", from_csv)
    if df.empty:
        return df, source

    df = df.rename(columns={
        "report_date": "date", "oil_bpd": "oil", "water_bpd": "water", "gas_mscfd": "gas",
        "flow_time": "on_stream_hrs", "tubing_pressure": "dp_tubing_psi",
        "casing_pressure": "annulus_press_psi",
    })
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if "watercut" not in df.columns and {"oil", "water"}.issubset(df.columns):
        df["watercut"] = (df["water"] / (df["oil"] + df["water"]).replace(0, np.nan)).fillna(0)
    return df, source


@st.cache_data(ttl=300)
def load_forecast():
    def from_csv():
        f = ML_DIR / "output" / "lstm_predictions.csv"
        if f.exists():
            return pd.read_csv(f)
        return pd.DataFrame(columns=["well_id", "forecast_date", "model_name", "predicted_oil"])
    return _db_or_csv("SELECT * FROM forecast_results", "forecast_results", from_csv)


@st.cache_data(ttl=300)
def load_sensors():
    """Reshaped from the SAME real daily production data as load_production()
    — real downhole gauge pressure/temperature (falling back to wellhead
    WHP/WHT where the downhole gauge reading is missing, which is common in
    this field), converted bar->psi. This is DAILY-AVERAGE real telemetry,
    not continuous SCADA — labelled as such in the dashboard tabs that use
    it. flowrate_bph is derived (real oil / real on-stream hours), not a
    separately measured rate."""
    def from_csv():
        df = pd.read_csv(INTEGRATION_DIR / "sensors.csv")
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df
    df, source = _db_or_csv("SELECT * FROM sensors_scada", "sensors_scada", from_csv)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df, source


@st.cache_data(ttl=300)
def load_events():
    """No real operational-events/intervention log was supplied for Volve
    in this dataset — rather than fabricate workovers/alarms, this returns
    an empty (correctly-shaped) frame. events.csv on disk is genuinely
    empty, not just this function short-circuiting, so the Data Explorer
    tab shows the same honest "no data" story."""
    def from_csv():
        f = INTEGRATION_DIR / "events.csv"
        if f.exists():
            df = pd.read_csv(f)
            if "timestamp" in df.columns:
                df["timestamp"] = pd.to_datetime(df["timestamp"])
            return df
        return pd.DataFrame(columns=["timestamp", "well_id", "event_type", "severity"])
    df, source = _db_or_csv("SELECT * FROM well_events", "well_events", from_csv)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df, source


@st.cache_data(ttl=300)
def load_pvt():
    """No real PVT sample data was supplied for Volve in this dataset —
    left empty rather than fabricated (see load_events())."""
    def from_csv():
        f = INTEGRATION_DIR / "pvt.csv"
        if f.exists():
            return pd.read_csv(f)
        return pd.DataFrame(columns=["well_id", "sample_date", "bubble_point_psi", "gor", "api_gravity"])
    return _db_or_csv("SELECT * FROM pvt_properties", "pvt_properties", from_csv)


@st.cache_data(ttl=300)
def load_wellbores():
    """Real depth ranges pulled from the LAS headers of the 3 logged
    wellbores (15/9-19 A/BT2/SR) — the 7 production wells have no depth
    data anywhere in the supplied dataset."""
    def from_csv():
        return pd.read_csv(INTEGRATION_DIR / "wellbores.csv")
    return _db_or_csv("SELECT * FROM wellbores", "wellbores", from_csv)


@st.cache_data(ttl=300)
def load_lithofacies():
    """Lithofacies labels derived DIRECTLY from the real, operator-
    interpreted CPI flag curves (SAND_FLAG/CARB_FLAG/COAL_FLAG) in the LAS
    files for 15/9-19 A/BT2/SR — a relabeling of real interpretation, not
    an ML prediction. (ml/lithofacies_classification.py's rule-based model
    predicted labels for the old synthetic well; that model has not been
    retrained on this real data yet — see the platform's data-swap notes.)"""
    def from_csv():
        f = ML_DIR / "output" / "lithofacies_labeled_log.csv"
        if f.exists():
            return pd.read_csv(f)
        return pd.DataFrame(columns=["well_id", "depth_ft", "lithofacies"])
    return _db_or_csv("SELECT * FROM lithofacies_predictions", "lithofacies_predictions", from_csv)


@st.cache_data(ttl=300)
def load_well_locations_geo():
    """Real field center (Volve, block 15/9, Norwegian North Sea) with
    SYNTHETIC small per-well offsets for map plotting — see the module
    docstring. coord_source on each row spells this out explicitly."""
    def from_csv():
        f = INTEGRATION_DIR / "well_locations.csv"
        if f.exists():
            return pd.read_csv(f)
        return pd.DataFrame(columns=["well_id", "field", "latitude", "longitude",
                                      "status", "coord_source"])
    return _db_or_csv("SELECT * FROM well_locations_geospatial", "well_locations_geospatial", from_csv)


@st.cache_data(ttl=300)
def load_field_geo_summary():
    def from_csv():
        f = INTEGRATION_DIR / "field_geospatial_summary.csv"
        if f.exists():
            return pd.read_csv(f)
        return pd.DataFrame(columns=["field", "wells", "producers", "injectors", "total_cum_oil"])
    return _db_or_csv("SELECT * FROM field_geospatial_summary", "field_geospatial_summary", from_csv)


@st.cache_data(ttl=300)
def load_quality_log():
    """Real data-quality findings from the Volve source data (e.g. the
    negative BORE_WAT_VOL rows in the raw spreadsheet) — no longer an
    always-empty stub; integration/data_quality_log.csv is written by
    build_volve_data.py from an actual check against the source file."""
    def from_csv():
        f = INTEGRATION_DIR / "data_quality_log.csv"
        if f.exists():
            return pd.read_csv(f)
        return pd.DataFrame(columns=["check_date", "check_type", "issue_count", "remarks"])
    return _db_or_csv("SELECT * FROM data_quality_log", "data_quality_log", from_csv)


# ==========================================================================
# SIX-MODEL COMPARISON (Random Forest, XGBoost, Arps, ARIMA, RNN, LSTM) —
# reads the outputs of ml/random_forest.py, ml/xgboost_model.py,
# ml/arps_decline.py, ml/arima_model.py, ml/rnn_forecast.py and
# ml/lstm_forecast.py's run_lstm_backtest_and_learning_curve(). All real
# models trained/fit on the real Volve production series — see each
# script's module docstring for the exact backtest/forecast methodology
# (ml/model_utils.py has the shared rules). Nothing here is fabricated;
# these functions just read what those scripts already wrote to
# ml/output/. A model whose script hasn't been run yet is silently
# skipped (empty contribution), not an error — lets the dashboard degrade
# gracefully rather than crash if only some of the 6 have been trained.
# ==========================================================================

MODEL_FORECAST_FILES = {
    "RandomForest": "randomforest_forecast_predictions.csv",
    "XGBoost": "xgboost_forecast_predictions.csv",
    "Arps": "arps_predictions.csv",
    "ARIMA": "arima_predictions.csv",
    "RNN": "rnn_predictions.csv",
    "LSTM": "lstm_forecast_predictions.csv",
}


@st.cache_data(ttl=300)
def load_all_model_forecasts():
    """Unified schema: well_id, forecast_date, model_name, predicted_oil,
    prediction_lower, prediction_upper, is_backtest. is_backtest=True rows
    cover the last 60 real days (held out, scored against real actuals);
    is_backtest=False rows are the genuine future forecast beyond the real
    data's last date."""
    frames = []
    for model_name, filename in MODEL_FORECAST_FILES.items():
        f = ML_DIR / "output" / filename
        if f.exists():
            df = pd.read_csv(f, parse_dates=["forecast_date"])
            frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["well_id", "forecast_date", "model_name", "predicted_oil",
                                      "prediction_lower", "prediction_upper", "is_backtest"]), "none yet"
    out = pd.concat(frames, ignore_index=True)
    return out, "ml/output/*_predictions.csv (real models, real backtest + forecast)"


@st.cache_data(ttl=300)
def load_model_comparison():
    """Per-well MAE/RMSE/MAPE/R2 for each of the 6 models on the real
    60-day backtest — see ml/compare_models.py's run_six_model_comparison()."""
    f = ML_DIR / "output" / "six_model_comparison.csv"
    if f.exists():
        return pd.read_csv(f), "ml/output/six_model_comparison.csv"
    return pd.DataFrame(columns=["well_id", "model_name", "mae", "rmse", "mape", "r2", "n",
                                  "rmse_rank_in_well"]), "not generated yet"


@st.cache_data(ttl=300)
def load_model_comparison_summary():
    """Same metrics averaged across all backtested wells, one row per model."""
    f = ML_DIR / "output" / "six_model_comparison_summary.csv"
    if f.exists():
        return pd.read_csv(f), "ml/output/six_model_comparison_summary.csv"
    return pd.DataFrame(columns=["model_name", "wells_scored", "mae_mean", "rmse_mean",
                                  "mape_mean", "r2_mean", "overall_rank"]), "not generated yet"


@st.cache_data(ttl=300)
def load_learning_curves():
    """Random Forest / XGBoost: bias-variance diagnostic — score vs
    TRAINING SET SIZE (sklearn learning_curve, cv=3). Returns
    (tree_df, tree_source)."""
    frames = []
    for fname in ["randomforest_learning_curve.csv", "xgboost_learning_curve.csv"]:
        f = ML_DIR / "output" / fname
        if f.exists():
            frames.append(pd.read_csv(f))
    if frames:
        return pd.concat(frames, ignore_index=True), "ml/output/*_learning_curve.csv (RF/XGB)"
    return pd.DataFrame(columns=["model_name", "train_size", "train_rmse_mean",
                                  "val_rmse_mean"]), "not generated yet"


@st.cache_data(ttl=300)
def load_deep_learning_curves():
    """RNN / LSTM: real epoch-by-epoch training loss / validation loss
    from the backtest training run (ml/rnn_forecast.py,
    ml/lstm_forecast.py's run_lstm_backtest_and_learning_curve())."""
    frames = []
    for fname in ["rnn_learning_curve.csv", "lstm_learning_curve.csv"]:
        f = ML_DIR / "output" / fname
        if f.exists():
            frames.append(pd.read_csv(f))
    if frames:
        return pd.concat(frames, ignore_index=True), "ml/output/{rnn,lstm}_learning_curve.csv"
    return pd.DataFrame(columns=["model_name", "well_id", "epoch", "loss",
                                  "val_loss"]), "not generated yet"


@st.cache_data(ttl=300)
def load_arima_order_selection():
    """AIC per (p,d,q) candidate order tried per well — ARIMA's answer to
    a learning curve (it's fit in closed form via MLE, not iteratively
    trained, so there's no loss-per-epoch curve; this is the analogous
    'which hyperparameters were tried and how did they score' view)."""
    f = ML_DIR / "output" / "arima_order_selection.csv"
    if f.exists():
        return pd.read_csv(f), "ml/output/arima_order_selection.csv"
    return pd.DataFrame(columns=["well_id", "p", "d", "q", "aic"]), "not generated yet"


@st.cache_data(ttl=300)
def load_arps_params():
    """Fitted qi/Di/b per well from ml/arps_decline.py — the starting
    values for the dashboard's interactive Arps b-exponent tuner."""
    f = ML_DIR / "output" / "arps_params.csv"
    if f.exists():
        return pd.read_csv(f), "ml/output/arps_params.csv"
    return pd.DataFrame(columns=["well_id", "qi_bpd", "Di_per_day", "b_exponent",
                                  "fit_converged", "last_real_date",
                                  "last_real_rate_bpd"]), "not generated yet"


@st.cache_data(ttl=300)
def load_arps_fit_diagnostics():
    """R^2/RMSE of the Arps curve fit against real history — NOT a
    training loss curve (Arps has no iterative training); see
    ml/arps_decline.py's module docstring."""
    f = ML_DIR / "output" / "arps_fit_diagnostics.csv"
    if f.exists():
        return pd.read_csv(f), "ml/output/arps_fit_diagnostics.csv"
    return pd.DataFrame(columns=["well_id", "fit_r2", "fit_rmse", "fit_mae",
                                  "n_points", "note"]), "not generated yet"


def load_las_file(file_obj_or_path):
    """Load a LAS file from an uploaded file object or a path string."""
    import io
    import lasio
    if hasattr(file_obj_or_path, "read"):
        content = file_obj_or_path.getvalue().decode("utf-8", errors="ignore")
        las = lasio.read(io.StringIO(content))
    else:
        las = lasio.read(str(file_obj_or_path))
    df = las.df().reset_index()
    df = df.rename(columns={df.columns[0]: "DEPT"})
    well_name = str(las.well.WELL.value) if "WELL" in las.well else "unknown"
    return las, df, well_name


# ==========================================================================
# DLIS — real raw wireline/MWD/mud-log data. No DLIS viewer existed before
# the Volve data swap; this is new. dlisio does lazy frame/channel
# indexing (it doesn't eagerly decode curve sample data), so cataloging is
# reasonably fast even for the larger files here (up to ~19 MB) — still
# cached for an hour since the file set on disk essentially never changes.
# ==========================================================================

DLIS_DIR = VOLVE_DIR / "DLIS"


@st.cache_data(ttl=3600, show_spinner="Cataloging DLIS files (first load only)...")
def load_dlis_catalog():
    """Scans every real .DLIS file and returns one row per (file, frame):
    well name, field, frame name, channel count, first few channel
    mnemonics, and index (depth/time) range. Files that fail to parse are
    included with an 'error' column instead of being silently dropped."""
    import dlisio

    rows = []
    if not DLIS_DIR.exists():
        return pd.DataFrame(rows)

    for f in sorted(DLIS_DIR.glob("*.DLIS")) + sorted(DLIS_DIR.glob("*.dlis")):
        try:
            with dlisio.dlis.load(str(f)) as files:
                for lf in files:
                    well_names = sorted({getattr(o, "well_name", None) for o in lf.origins} - {None})
                    field_names = sorted({getattr(o, "field_name", None) for o in lf.origins} - {None})
                    if not lf.frames:
                        rows.append({"file": f.name, "well_id": ", ".join(well_names) or "unknown",
                                     "field": ", ".join(field_names) or "VOLVE", "frame": None,
                                     "n_channels": 0, "channels_preview": "", "error": None})
                    for fr in lf.frames:
                        chans = [c.name for c in fr.channels]
                        rows.append({
                            "file": f.name,
                            "well_id": ", ".join(well_names) or "unknown",
                            "field": ", ".join(field_names) or "VOLVE",
                            "frame": fr.name,
                            "n_channels": len(chans),
                            "channels_preview": ", ".join(chans[:8]) + ("..." if len(chans) > 8 else ""),
                            "error": None,
                        })
        except Exception as e:
            rows.append({"file": f.name, "well_id": "unknown", "field": "VOLVE", "frame": None,
                         "n_channels": 0, "channels_preview": "", "error": str(e)[:200]})

    return pd.DataFrame(rows)


def load_dlis_curves(filename: str, frame_name: str, channel_names: list[str], max_rows: int = 20000):
    """Loads specific channels from one frame of one real DLIS file as a
    DataFrame indexed by the frame's index channel (depth or time). Reading
    is scoped to the requested channels/frame only — not the whole file —
    to keep this responsive even for the larger raw logs. Downsamples to
    max_rows (even stride) for plotting if the frame is longer than that,
    so a multi-million-row raw MWD log doesn't freeze the browser."""
    import dlisio

    path = DLIS_DIR / filename
    with dlisio.dlis.load(str(path)) as files:
        for lf in files:
            for fr in lf.frames:
                if fr.name != frame_name:
                    continue
                curves = fr.curves()
                cols = {}
                for ch in channel_names:
                    if ch in curves.dtype.names:
                        cols[ch] = curves[ch]
                index_name = fr.index if fr.index else (curves.dtype.names[0] if curves.dtype.names else None)
                if index_name and index_name in curves.dtype.names and index_name not in cols:
                    cols[index_name] = curves[index_name]
                df = pd.DataFrame(cols)
                if len(df) > max_rows:
                    stride = len(df) // max_rows
                    df = df.iloc[::stride].reset_index(drop=True)
                return df, index_name
    return pd.DataFrame(), None
