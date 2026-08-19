# Digital Oilfield Platform — Capstone Extension

This extends the existing Digital Oilfield Platform with a classification module,
a master-data reconciliation layer for the newly supplied field data, and a full
interactive Streamlit dashboard.

## Where this goes

Drop these folders straight into your existing `DigitalOilfieldPlatform/` root —
nothing here replaces or conflicts with anything already there:

```
integration/    NEW folder
ml/             adds 2 new files to the existing folder (doesn't touch the rest)
dashboard/      NEW folder
database/migrations/   NEW folder
notebooks/      NEW folder
docker/docker-compose.yml   REPLACES the existing one (adds 2 services — diff below)
requirements.txt            REPLACES the existing one (adds 3 packages)
```

## What was added

```
integration/                       NEW — master-data reconciliation + ETL for uploaded sources
  reconcile_wells.py                 resolves well-ID mismatches across FOUR source groups
  load_external_sources.py           loads everything into PostgreSQL
  *.csv                              the uploaded source files (staged copies)
  output/
    wells_master_unified.csv         reconciled well master (31 wells)
    well_id_crosswalk.csv            source_id -> canonical_id mapping, for audit
    field_geospatial_summary.csv

ml/
  lithofacies_classification.py    NEW — RF + Logistic Regression, compared, best saved
  N-01.las                           single-well LAS file (used by the LAS Viewer tab)
  welllogs_for_orange.csv          NEW — REAL ground-truth facies labels, 6 wells
  output/
    lithofacies_model_comparison.csv
    lithofacies_best_model.pkl
    lithofacies_labeled_log.csv
    lithofacies_track.png

database/migrations/
  002_capstone_extensions.sql      NEW — 9 new tables (see below)

dashboard/                         NEW — the Streamlit app
  app.py                             11 tabs, ~730 lines
  data_access.py                     Postgres-first / CSV-fallback data layer + Ollama host resolver

docker/docker-compose.yml          UPDATED — added streamlit_dashboard + ollama services
requirements.txt                   UPDATED — added streamlit, lasio, folium
```

## Run order

```bash
# 1. Reconcile the well master data (writes integration/output/)
cd integration
python reconcile_wells.py

# 2. Train the lithofacies classifier (writes ml/output/)
cd ../ml
python lithofacies_classification.py

# 3. Start the full stack, including the new dashboard + Ollama
cd ../docker
docker compose up -d --build

# 4. Load everything into PostgreSQL (from inside oilfield_app, or your host)
docker compose exec oilfield_app python integration/load_external_sources.py --db-host postgres
# — or, running on your host machine instead of in a container:
#   python integration/load_external_sources.py --db-host localhost
```

Dashboard: **http://localhost:8501**
Ollama API: **http://localhost:11434** (the `ollama` container auto-pulls `llama3` on first start — swap the model name in `docker-compose.yml`'s `ollama` service if you want a different one)

The dashboard works even if you skip steps 1–4 — `dashboard/data_access.py` falls
back to reading the CSV/parquet files directly, and shows exactly which source
(`database` vs `csv (offline fallback)`) it's using for each dataset, plus live
Postgres/Ollama reachability, in the sidebar's status panel.

**Note on `002_capstone_extensions.sql`:** PostgreSQL's Docker image only
auto-runs `.sql` files sitting *directly* in `/docker-entrypoint-initdb.d`, and
only on a brand-new empty database volume. Because this file lives in a
`migrations/` subfolder and you likely already have data in `postgres_data`,
it will **not** run automatically — `load_external_sources.py` applies it
itself (via SQLAlchemy) every time it runs, so step 4 above is the one that
actually creates these tables. No extra step needed, just don't expect it to
appear from a `docker compose up` alone.

## New database tables

| Table | Source | Notes |
|---|---|---|
| `wells_master_unified` | `reconcile_wells.py` output | 31 canonical wells, audit trail of source system(s) |
| `sensors_scada` | `sensors.csv` | hourly pressure/temp/flowrate |
| `well_events` | `events.csv` | operational event log |
| `pvt_properties` | `pvt.csv` | fluid properties per well |
| `wellbores` | `wellbores.csv` | trajectory data |
| `production_secondary` | `production.csv` | Nefertari/Rashida group — different well group and cadence from `production_daily` |
| `well_log_curves` | `N-01.las` | long/tidy format — one row per depth sample per curve |
| `lithofacies_predictions` | `lithofacies_classification.py` output | now real ground-truth-trained predictions, 6002 rows across 6 wells |
| `well_locations_geospatial` | `well_locations.csv` | **NEW** — 21-well Module D geospatial register with real pad assignments |
| `field_geospatial_summary` | `field_geospatial_summary.csv` | **NEW** — field-level rollup |

## The dashboard's 11 tabs

1. **KPIs** — active wells, totals, water cut, data quality snapshot, recent events
2. **Production Trend** — primary pipeline vs the Nefertari/Rashida feed vs combined, with rolling average
3. **Forecast (LSTM)** — actual vs forecast, reads `forecast_results` (populate it by running the `oilfield_forecasting_pipeline` DAG)
4. **Well Performance** — ranking, per-well decline curve
5. **Pressure / SCADA** — line charts per well/metric from `sensors_scada`
6. **Map** — well locations, now 31 wells (up from 16) with the geospatial register merged in
7. **Production vs Pressure** — joins production and SCADA on well+day, dual-axis chart, correlation scatter
8. **LAS Viewer** — upload any LAS, or use the bundled `N-01.las`; GR/RHOB-NPHI/Resistivity tracks plus the predicted lithofacies track
9. **Ask the Data** — Ollama or rule-based function-calling chatbot; Ollama connection now auto-resolves to the Docker service name, with live reachability shown in the sidebar
10. **Geospatial** — **UPDATED**: for Nefertari/Rashida, uses the *real* pad assignments from `well_locations.csv` instead of guessing with KMeans; the Zahra/Dabaa/Gebel group (no predefined pads) still uses KMeans clustering as before
11. **Data Explorer** — generic CSV/LAS upload and browse, independent of the fixed tabs above

## Known limitations / findings (by design, not oversights)

- **The classification module now uses real labels** (`welllogs_for_orange.csv` — 6 wells, 6002 rows, SHALE/SAND from core data), not the rule-based proxy from the first version. Trained with a **by-well split** (one well held out entirely), not a random row split, because adjacent depth samples in the same well are spatially correlated — a random split would leak information. Result: **Random Forest 90.5% accuracy, F1 0.88, AUC 0.97** on the held-out well — a real, honest number, unlike the trivial 100% the rule-based version produced.
- **`well_locations.csv` (21 wells) and `wells_dbms.csv`/`pvt.csv`/`wellbores.csv` (8 wells) are two independently-generated datasets that happen to reuse the same `NFR-01..06` ID scheme.** For those 6 shared IDs, well_type actively disagrees for 4 of them (e.g. `NFR-01` is "Producer" in one source, "Injector" in the other). `well_locations.csv` wins for field/well_type/status/coordinates in `wells_master_unified` since it's the complete, purpose-built geospatial register; PVT/wellbore attributes from the other source are kept as supplementary, joined by ID, with the conflict documented rather than hidden.
- **2 wells still have no coordinates**: `RSH-01`/`RSH-02` (from `wells_dbms.csv`) aren't covered by `well_locations.csv`, which uses `RSH-11`..`RSH-21` numbering for its 11 Rashida wells instead. Down from 8 missing in the previous version.
- **`EGB-E02` has conflicting records** between `wells.csv` and `well_reference.csv` (different depth, coordinates, and well type) — unchanged from the first version, still flagged rather than silently resolved.
- **The Geospatial tab's gathering-network sketch is simplified**, not a replacement for the full Module D notebook's rigorous network design (proper metric CRS, true minimum-spanning-tree, HSE buffer/encroachment checks against real receptors).
- **`Module_D_Geospatial_Summary.xlsx`** is a formatted report generated *from* `well_locations.csv` (it says so on its own "Well Inventory" sheet) — not an independent data source, so it wasn't loaded into the database, just kept in `notebooks/` for reference.
