CREATE TABLE IF NOT EXISTS wells_master
(
    well_id VARCHAR(50) PRIMARY KEY,
    well_name VARCHAR(100),
    field_name VARCHAR(100),
    reservoir VARCHAR(100),
    completion_type VARCHAR(50)
);

CREATE TABLE IF NOT EXISTS production_daily
(
    id SERIAL PRIMARY KEY,

    report_date DATE,

    well_id VARCHAR(50),

    flow_time DOUBLE PRECISION,

    oil_bpd DOUBLE PRECISION,

    water_bpd DOUBLE PRECISION,

    gas_mscfd DOUBLE PRECISION,

    choke_size DOUBLE PRECISION,

    tubing_pressure DOUBLE PRECISION,

    casing_pressure DOUBLE PRECISION,

    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS data_quality_log
(
    id SERIAL PRIMARY KEY,

    check_date TIMESTAMP,

    check_type VARCHAR(50),

    issue_count INTEGER,

    remarks TEXT
);

CREATE TABLE IF NOT EXISTS forecast_results
(
    id SERIAL PRIMARY KEY,

    forecast_date DATE,

    model_name VARCHAR(50),

    well_id VARCHAR(50),

    predicted_oil DOUBLE PRECISION,

    prediction_lower DOUBLE PRECISION,

    prediction_upper DOUBLE PRECISION,

    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);