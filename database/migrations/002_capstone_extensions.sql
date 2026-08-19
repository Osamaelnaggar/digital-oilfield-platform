-- database/migrations/002_capstone_extensions.sql
--
-- Digital Oilfield Platform — Capstone extension
-- Adds tables for the newly-integrated data sources: unified well master,
-- SCADA sensor readings, well events, PVT properties, wellbores, and
-- lithofacies predictions.
--
-- Run AFTER schema.sql. Uses well_id as the join key throughout, matching
-- the canonical IDs produced by integration/reconcile_wells.py.

-- Unified, reconciled well master (supersedes/extends wells_master for
-- wells sourced from the three uploaded systems, see integration/ for how
-- these IDs were resolved).
CREATE TABLE IF NOT EXISTS wells_master_unified (
    well_id         VARCHAR(20) PRIMARY KEY,
    field           VARCHAR(50),
    depth_m         NUMERIC,
    latitude        NUMERIC,
    longitude       NUMERIC,
    status          VARCHAR(20),
    source_systems  VARCHAR(200)   -- audit trail: which source file(s) this row came from
);

-- Hourly SCADA sensor readings (sensors.csv)
CREATE TABLE IF NOT EXISTS sensors_scada (
    id              SERIAL PRIMARY KEY,
    timestamp       TIMESTAMP NOT NULL,
    well_id         VARCHAR(20) NOT NULL,
    pressure_psi    NUMERIC,
    temp_c          NUMERIC,
    flowrate_bph    NUMERIC,
    unit            VARCHAR(10)
);
CREATE INDEX IF NOT EXISTS idx_scada_well_time ON sensors_scada (well_id, timestamp);

-- Operational events log (events.csv)
CREATE TABLE IF NOT EXISTS well_events (
    event_id        VARCHAR(20) PRIMARY KEY,
    timestamp       TIMESTAMP NOT NULL,
    well_id         VARCHAR(20) NOT NULL,
    event_type      VARCHAR(30),
    severity        VARCHAR(10),
    engineer        VARCHAR(50)
);

-- PVT / fluid properties (pvt.csv)
CREATE TABLE IF NOT EXISTS pvt_properties (
    well_id             VARCHAR(20) PRIMARY KEY,
    api_gravity         NUMERIC,
    gor_scf_bbl         NUMERIC,
    bubble_point_psi    NUMERIC
);

-- Wellbore trajectory (wellbores.csv)
CREATE TABLE IF NOT EXISTS wellbores (
    wellbore_id     VARCHAR(20) PRIMARY KEY,
    well_id         VARCHAR(20) NOT NULL,
    trajectory      VARCHAR(20),
    total_depth_ft  NUMERIC
);

-- Secondary production feed (production.csv — Nefertari/Rashida group,
-- kept separate from the pipeline's own production_daily table because it
-- uses a different well-ID group and monthly-ish cadence, not the daily
-- Excel-report cadence the rest of the platform is built around).
CREATE TABLE IF NOT EXISTS production_secondary (
    id          SERIAL PRIMARY KEY,
    well_id     VARCHAR(20) NOT NULL,
    date        DATE NOT NULL,
    oil_bbl     NUMERIC,
    gas_mcf     NUMERIC,
    water_bbl   NUMERIC
);

-- Well-log curves, landed from LAS files (long/tidy format: one row per
-- depth sample per curve, so any curve set from any LAS file fits without
-- a schema change).
CREATE TABLE IF NOT EXISTS well_log_curves (
    id          SERIAL PRIMARY KEY,
    well_id     VARCHAR(20) NOT NULL,
    depth_ft    NUMERIC NOT NULL,
    curve       VARCHAR(20) NOT NULL,
    value       NUMERIC
);
CREATE INDEX IF NOT EXISTS idx_logcurve_well_depth ON well_log_curves (well_id, depth_ft);

-- Lithofacies predictions (output of ml/lithofacies_classification.py)
CREATE TABLE IF NOT EXISTS lithofacies_predictions (
    id              SERIAL PRIMARY KEY,
    well_id         VARCHAR(20) NOT NULL,
    depth_ft        NUMERIC NOT NULL,
    lithofacies     VARCHAR(30),
    model_name      VARCHAR(30),        -- which of RF / Logistic Regression produced this row
    predicted_at    TIMESTAMP DEFAULT NOW()
);

-- Geospatial well register (well_locations.csv, Module D — 21 wells,
-- Nefertari + Rashida). Authoritative for lat/lon and pad assignment for
-- these fields; see integration/reconcile_wells.py for how this reconciles
-- (and conflicts) with wells_dbms_csv-sourced attributes for the 6
-- NFR-01..06 IDs that appear in both.
CREATE TABLE IF NOT EXISTS well_locations_geospatial (
    well_id         VARCHAR(20) PRIMARY KEY,
    pad             VARCHAR(50),
    field           VARCHAR(50),
    well_type       VARCHAR(20),
    status          VARCHAR(20),
    cum_oil_bbl     NUMERIC,
    latitude        NUMERIC,
    longitude       NUMERIC
);

-- Field-level geospatial rollup (field_geospatial_summary.csv)
CREATE TABLE IF NOT EXISTS field_geospatial_summary (
    field           VARCHAR(50) PRIMARY KEY,
    wells           INTEGER,
    producers       INTEGER,
    injectors       INTEGER,
    total_cum_oil   NUMERIC
);
