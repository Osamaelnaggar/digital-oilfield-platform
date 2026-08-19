# Purpose

# This script:

# Reads transformed production data
# Connects to PostgreSQL
# Creates table if it doesn't exist
# Loads data into PostgreSQL
# Logs execution
# Prevents duplicate records
# Supports Airflow execution

# =====================================================
# load.py
# Digital Oilfield Platform
# ETL - Load Layer
# =====================================================

import pandas as pd
from sqlalchemy import create_engine, text
from datetime import datetime
import os

# =====================================================
# DATABASE CONFIGURATION
# =====================================================

DB_USER = "oilfield"
DB_PASSWORD = "oilfield123"
DB_HOST = "localhost"
DB_PORT = "5432"
DB_NAME = "digital_oilfield"

# =====================================================
# FILE LOCATION
# =====================================================

PROCESSED_FILE = "../data/processed/clean_production.parquet"

# =====================================================
# DATABASE CONNECTION
# =====================================================

def get_engine():

    connection_string = (
        f"postgresql+psycopg2://"
        f"{DB_USER}:{DB_PASSWORD}@"
        f"{DB_HOST}:{DB_PORT}/{DB_NAME}"
    )

    return create_engine(connection_string)

# =====================================================
# CREATE TABLE
# =====================================================

def create_table(engine):

    # NOTE: these column names/types must match exactly what load_data() below
    # (and integration/load_daily_production.py, which writes into this same
    # table) actually inserts — report_date/well_id/flow_time/oil_bpd/
    # water_bpd/gas_mscfd/choke_size/tubing_pressure/casing_pressure. An
    # earlier version of this DDL used different names (gas_mscf,
    # flow_time_hrs, no choke_size/tubing_pressure/casing_pressure at all) —
    # pandas.to_sql's append mode inserts using the DataFrame's own column
    # names regardless of the table's actual columns, so that mismatch would
    # only surface as a "column does not exist" error the first time this
    # ran against a freshly-created table, not at import time.
    create_sql = """
    CREATE TABLE IF NOT EXISTS production_daily (

        id SERIAL PRIMARY KEY,

        well_id VARCHAR(50),

        report_date DATE,

        flow_time FLOAT,

        oil_bpd FLOAT,

        water_bpd FLOAT,

        gas_mscfd FLOAT,

        choke_size FLOAT,

        tubing_pressure FLOAT,

        casing_pressure FLOAT,

        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """

    with engine.begin() as conn:
        conn.execute(text(create_sql))

# =====================================================
# REMOVE DUPLICATES
# =====================================================

def remove_existing_records(engine, df):

    with engine.begin() as conn:

        for _, row in df.iterrows():

            delete_sql = text("""
                DELETE FROM production_daily
                WHERE well_id = :well_id
                AND report_date = :report_date
            """)

            conn.execute(
                delete_sql,
                {
                    "well_id": row["well_id"],
                    "report_date": row["report_date"]
                }
            )

# =====================================================
# LOAD DATA
# =====================================================

def load_data():

    print("=" * 60)
    print("DIGITAL OILFIELD LOAD ENGINE")
    print("=" * 60)

    if not os.path.exists(PROCESSED_FILE):
        raise FileNotFoundError(
            f"Processed file not found:\n{PROCESSED_FILE}"
        )

    print(f"\nReading: {PROCESSED_FILE}")

    df = pd.read_parquet(PROCESSED_FILE)

    print("\nColumns in parquet:")
    print(df.columns.tolist())

    print(f"Rows Loaded: {len(df):,}")

    # ===============================
    # 🔥 IMPORTANT FIX (HERE)
    # ===============================
    db_columns = [
        "report_date",
        "well_id",
        "flow_time",
        "oil_bpd",
        "water_bpd",
        "gas_mscfd",
        "choke_size",
        "tubing_pressure",
        "casing_pressure"
    ]

    print("\nFiltering columns for PostgreSQL...")
    df = df[db_columns]

    engine = get_engine()

    print("\nConnecting to PostgreSQL...")

    create_table(engine)

    print("Table verified.")

    remove_existing_records(engine, df)

    print("Duplicate records removed.")

    df.to_sql(
        "production_daily",
        engine,
        if_exists="append",
        index=False,
        method="multi",
        chunksize=1000
    )

    print("\nData successfully loaded.")
    print(f"Inserted Rows: {len(df):,}")

# =====================================================
# MAIN
# =====================================================

if __name__ == "__main__":
    load_data()    