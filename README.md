# Digital Oilfield Platform

An end-to-end digital oilfield / MLOps platform built on **Equinor's real, public Volve North Sea field dataset** — production data, well logs (LAS/DLIS), and a six-model oil-production forecast comparison, served through an interactive Streamlit dashboard and orchestrated with Airflow.

This started as a capstone project on synthetic multi-field data and has since been rebuilt end-to-end on real field data, with a genuine six-model forecasting comparison added on top. See [Version & history](#version--history) below.

## What's real vs. synthetic

Everything meaningful in this platform runs on **real data** — nothing here is a toy demo:

| Data | Status |
|---|---|
| Daily/monthly oil, gas, water production (7 real wells) | **Real** — Equinor Volve production data |
| Downhole/wellhead pressure & temperature | **Real** — reshaped from the same production data, unit-converted (bar→psi) |
| Petrophysical LAS logs, raw DLIS wireline/MWD/mud logs | **Real** — Volve's own well-log archive |
| Lithofacies labels | **Real** — derived directly from Volve's own operator-interpreted CPI flags, not an ML guess |
| Six-model forecast comparison (RF, XGBoost, Arps, ARIMA, RNN, LSTM) | **Real** — all six trained/fit on real production, backtested against real held-out days |
| Per-well map coordinates | **Partially synthetic** — real field center, fabricated small per-well offsets (no real per-well surface coordinates exist in the source data) — clearly flagged in the dashboard |
| Operational events, PVT samples, wellbore trajectory | **Not fabricated** — no real source exists in this dataset, so these are left empty rather than invented |

Full detail lives in the module docstrings of `dashboard/data_access.py` and `ml/model_utils.py`.

## Features

- **Interactive Streamlit dashboard** (13 tabs): KPIs, production trend, an all-model forecast tab (pick a well and a model, see Low/Med/High predictions), well performance ranking, pressure/SCADA, map, production-vs-pressure correlation, LAS log viewer, DLIS raw log viewer, an LLM-powered "Ask the Data" chat (Ollama, with a rule-based fallback), geospatial analysis, a generic CSV/LAS data explorer, and a detailed six-model comparison tab (backtest metrics, learning curves, Arps tuner).
- **Six-model oil-production forecasting**, all backtested the same way (last 60 real days held out per well, scored against real actuals) and all producing a genuine 90-day forward forecast:
  - Random Forest & XGBoost (recursive multi-step, engineered lag/decline features)
  - Arps decline-curve analysis (classic reservoir-engineering hyperbolic/exponential fit, with an interactive b-exponent tuner in the dashboard)
  - ARIMA (order selected per well via AIC grid search)
  - RNN (SimpleRNN) and LSTM (gated recurrent) deep learning forecasters — RNN acts as a simpler baseline to see whether LSTM's extra gating complexity earns its keep on this dataset
- **Airflow orchestration**: a daily ingestion DAG and a forecasting DAG that trains all six models and regenerates the comparison report.
- **ETL pipeline**: raw Volve Excel → staged → cleaned → PostgreSQL, with a CSV/parquet fallback so the dashboard works even without Docker running.
- **Lithofacies classification**: Random Forest vs. Logistic Regression on real CPI logs, held-out-well split.

## Architecture

```
Volve source files (Excel / LAS / DLIS)
        │
        ▼
   etl/extract.py → staging_production.parquet
        │
   etl/transform.py → clean_production.parquet
        │
   etl/load.py → PostgreSQL (production_daily)
        │
        ├──► ml/feature_engineering.py → ml_features.parquet (lags, rolling stats, decline features)
        │           │
        │           ├─► ml/random_forest.py, xgboost_model.py, arps_decline.py,
        │           │   arima_model.py, rnn_forecast.py, lstm_forecast.py
        │           │           │
        │           │           ▼
        │           └─► ml/compare_models.py → six_model_comparison.csv
        │
        ▼
   dashboard/app.py (Streamlit, 13 tabs) ◄── dashboard/data_access.py (Postgres-first, CSV fallback)
```

Orchestrated by two Airflow DAGs (`airflow/dags/daily_ingestion_dag.py`, `forecasting_dag.py`), all running in Docker Compose alongside PostgreSQL, pgAdmin, and an optional Ollama LLM service.

## Tech stack

Python, Pandas/NumPy, PostgreSQL, Docker Compose, Apache Airflow, Streamlit, Plotly, scikit-learn, XGBoost, TensorFlow/Keras, statsmodels, SciPy, lasio, dlisio.

## Getting the data

The real Volve dataset (`Volove Data North Sea/` — production Excel + LAS + DLIS files, ~195 MB) is **not included in this repository** (too large for git, and Equinor distributes it separately). To run this project:

1. Download the Volve dataset from Equinor's public release (search "Volve field data Equinor" — released under CC BY-NC-SA 4.0).
2. Place it at `Volove Data North Sea/` in the project root, with the same `DLIS/`, `LAS/`, `Production_data/` subfolder structure the scripts expect (see `ml/arps_decline.py` / `dashboard/data_access.py` for exact expected paths).
3. Once in place, the ETL pipeline and all six models can regenerate every processed file, model artifact, and dashboard output from scratch.

Small derived results (six-model comparison CSVs, predictions, learning curves under `ml/output/`) **are** committed to this repo, so you can browse real results without re-running the pipeline.

## How to run

### Option A — full stack via Docker (recommended)

```bash
git clone https://github.com/<your-username>/digital-oilfield-platform.git
cd digital-oilfield-platform

# 1. Place the real Volve dataset at ./Volove Data North Sea/ (see "Getting the data" above)

# 2. Start everything — Postgres, Airflow, the Streamlit dashboard, pgAdmin, Ollama
cd docker
docker compose up -d --build

# 3. Run the ETL + ML pipeline (from inside the app container, or your host with the
#    packages installed — see Option B)
docker compose exec oilfield_app python etl/extract.py
docker compose exec oilfield_app python etl/transform.py
docker compose exec oilfield_app python etl/load.py
docker compose exec oilfield_app python ml/feature_engineering.py
docker compose exec oilfield_app python ml/random_forest.py
docker compose exec oilfield_app python ml/xgboost_model.py
docker compose exec oilfield_app python ml/arps_decline.py
docker compose exec oilfield_app python ml/arima_model.py
docker compose exec oilfield_app python ml/rnn_forecast.py
docker compose exec oilfield_app python ml/lstm_forecast.py
docker compose exec oilfield_app python ml/compare_models.py
```

Or trigger the `daily_oilfield_ingestion_pipeline` and `oilfield_forecasting_pipeline` DAGs from the Airflow UI instead of running scripts by hand — same effect, scheduled/automated.

**URLs once running:**

| Service | URL |
|---|---|
| Streamlit dashboard | http://localhost:8501 |
| Airflow webserver | http://localhost:8081 |
| pgAdmin | http://localhost:5050 |
| PostgreSQL | localhost:5432 |
| Ollama API | http://localhost:11434 |

### Option B — dashboard only, no Docker

The dashboard falls back to reading CSV/parquet files directly if PostgreSQL isn't reachable, so you can run it standalone:

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

# (optional) regenerate the pipeline outputs first — see Option A step 3
streamlit run dashboard/app.py
```

The sidebar's "Data source status" panel shows exactly which source (`database` vs. `csv (offline fallback)`) each dataset is coming from.

## Project structure

```
airflow/dags/         Airflow DAG definitions (ingestion + forecasting pipelines)
dashboard/             Streamlit app (app.py) + data-access layer (data_access.py)
data/                  processed/models/predictions — regenerated by the pipeline, not versioned
docker/                docker-compose.yml + service Dockerfiles
etl/                   extract → transform → load
integration/           master-data reconciliation, well-ID crosswalks
ml/                    feature engineering + all 6 forecasting models + lithofacies classifier
  output/              six-model comparison results, predictions, learning curves (versioned)
monitoring/            failure handling, data-quality email alerts
config/                database.ini (local Docker default credentials — change for real deployments)
requirements.txt
```

## Results (six-model comparison, real backtest)

Every model is backtested identically: the last 60 real production days per well are held out, and each model's predictions are scored against those real actuals.

| Model | Mean RMSE (bbl/d) | Mean MAPE | Notes |
|---|---|---|---|
| Random Forest | 562 | 434% | Recursive multi-step, engineered lag/decline features — best overall |
| XGBoost | 575 | 434% | Same feature set as RF, close 2nd |
| ARIMA | 606 | 306% | Order auto-selected per well |
| LSTM | 1,093 | 434% | Data-limited (~700–900 real days/well) |
| RNN (SimpleRNN) | 1,153 | 355% | Simple recurrent architecture — contrast baseline against LSTM's gated cells |
| Arps decline | 1,365 | 205% | Classical method — assumes smooth decline, hurt by real workovers/shut-ins |

(MAPE is skewed high by a couple of wells with very low real production rates near end-of-life, where even small absolute errors become huge percentages — RMSE is the more reliable ranking signal here.)

Full numbers are in `ml/output/six_model_comparison_summary.csv` and the dashboard's Model Comparison tab — re-run `ml/compare_models.py` after retraining to refresh this table.

## Known limitations

- Recursive multi-step forecasting (all 6 models) compounds error over the horizon — accuracy degrades further out, most visibly for wells nearing end-of-life.
- Arps assumes smooth monotonic decline; several real Volve wells have workovers/shut-ins that violate this, which shows up honestly in its backtest scores rather than being hidden.
- RNN/LSTM are trained per well on ~2–3 years of daily data each — genuinely data-limited for deep learning; a pooled multi-well model is a natural next step (see the dashboard's closing suggestions).
- Per-well map coordinates include a synthetic offset (see "What's real vs. synthetic" above).

## Version & history

**Current version: v1.0.0**

- **v1** (unreleased, local only) — capstone platform on fully synthetic data (5 fictional fields, ~32 fabricated wells).
- **v2** (folded into this v1.0.0 GitHub release) — full swap to Equinor's real Volve North Sea dataset (real production, pressure, LAS/DLIS logs, lithofacies), plus the six-model forecast comparison (Arps, ARIMA, RNN added alongside RF/XGBoost/LSTM), decline-curve feature engineering, a redesigned all-model Forecast tab (Low/Med/High), and the Model Comparison dashboard tab.

## Author

**Osama El Naggar**
Data Management / GIS Coordinator — DANA Petroleum (oil & gas)

## License

Code is licensed under [MIT](LICENSE). The real Volve dataset used by this project is Equinor's own data, published separately under CC BY-NC-SA 4.0 — see [Getting the data](#getting-the-data).
