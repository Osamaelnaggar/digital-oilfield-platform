"""
integration/load_external_sources.py

Digital Oilfield Platform — Capstone extension
Loads the reconciled well master + all uploaded source files (sensors,
events, PVT, wellbores, production, LAS curves, lithofacies predictions)
into PostgreSQL, using the schema in database/migrations/002_capstone_extensions.sql.

Usage:
    python load_external_sources.py                     # uses config/database.ini
    python load_external_sources.py --db-host postgres  # override host (inside Docker)

Run reconcile_wells.py and ml/lithofacies_classification.py first —
this script expects their output files to already exist.
"""

import argparse
import configparser
from pathlib import Path

import lasio
import pandas as pd
from sqlalchemy import create_engine, text

HERE = Path(__file__).parent
PROJECT_ROOT = HERE.parent


def get_engine(db_host_override: str | None = None):
    cfg = configparser.ConfigParser()
    cfg.read(PROJECT_ROOT / "config" / "database.ini")
    if cfg.has_section("postgresql"):
        p = cfg["postgresql"]
        host = db_host_override or p.get("host", "localhost")
        user, pw = p.get("user", "oilfield"), p.get("password", "oilfield123")
        db, port = p.get("database", "digital_oilfield"), p.get("port", "5432")
    else:
        host = db_host_override or "localhost"
        user, pw, db, port = "oilfield", "oilfield123", "digital_oilfield", "5432"
    url = f"postgresql+psycopg2://{user}:{pw}@{host}:{port}/{db}"
    return create_engine(url)


def apply_schema(engine):
    sql_path = PROJECT_ROOT / "database" / "migrations" / "002_capstone_extensions.sql"
    raw = sql_path.read_text()
    # Strip full-line SQL comments BEFORE splitting on ';' — a semicolon
    # inside a comment must never be treated as a statement boundary.
    no_comments = "\n".join(
        ln for ln in raw.splitlines() if not ln.strip().startswith("--")
    )
    with engine.begin() as conn:
        for stmt in no_comments.split(";"):
            stmt = stmt.strip()
            if stmt:
                conn.execute(text(stmt))
    print("Schema extensions applied.")


def load_table(engine, df: pd.DataFrame, table: str, if_exists="replace"):
    df.to_sql(table, engine, if_exists=if_exists, index=False)
    print(f"  {table}: {len(df)} rows")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-host", default=None, help="Override DB host, e.g. 'postgres' when running inside Docker")
    args = parser.parse_args()

    engine = get_engine(args.db_host)
    apply_schema(engine)

    print("\nLoading reconciled well master...")
    wells = pd.read_csv(HERE / "output" / "wells_master_unified.csv")
    load_table(engine, wells, "wells_master_unified")

    print("\nLoading SCADA sensors...")
    sensors = pd.read_csv(HERE / "sensors.csv", parse_dates=["timestamp"])
    load_table(engine, sensors, "sensors_scada")

    print("\nLoading well events...")
    events = pd.read_csv(HERE / "events.csv", parse_dates=["timestamp"])
    load_table(engine, events, "well_events")

    print("\nLoading PVT properties...")
    pvt = pd.read_csv(HERE / "pvt.csv")
    load_table(engine, pvt, "pvt_properties")

    print("\nLoading wellbores...")
    wellbores = pd.read_csv(HERE / "wellbores.csv")
    load_table(engine, wellbores, "wellbores")

    print("\nLoading secondary production feed...")
    prod = pd.read_csv(HERE / "production.csv", parse_dates=["date"])
    load_table(engine, prod, "production_secondary")

    print("\nLoading LAS log curves (long format)...")
    las_path = PROJECT_ROOT / "ml" / "N-01.las"
    if las_path.exists():
        las = lasio.read(str(las_path))
        log_df = las.df().reset_index().rename(columns={"DEPT": "depth_ft"})
        well_id = str(las.well.WELL.value) if "WELL" in las.well else "NFR-01"
        curve_cols = [c for c in log_df.columns if c != "depth_ft"]
        long_df = log_df.melt(id_vars="depth_ft", value_vars=curve_cols,
                               var_name="curve", value_name="value")
        long_df["well_id"] = well_id
        load_table(engine, long_df[["well_id", "depth_ft", "curve", "value"]], "well_log_curves")
    else:
        print(f"  skipped — {las_path} not found")

    print("\nLoading geospatial well register (Module D, 21 wells)...")
    geo_path = HERE / "well_locations.csv"
    if geo_path.exists():
        geo = pd.read_csv(geo_path)
        load_table(engine, geo, "well_locations_geospatial")
    else:
        print(f"  skipped — {geo_path} not found")

    print("\nLoading field geospatial summary...")
    fgs_path = HERE / "field_geospatial_summary.csv"
    if fgs_path.exists():
        fgs = pd.read_csv(fgs_path)
        load_table(engine, fgs, "field_geospatial_summary")
    else:
        print(f"  skipped — {fgs_path} not found")

    print("\nLoading lithofacies predictions...")
    fac_path = PROJECT_ROOT / "ml" / "output" / "lithofacies_labeled_log.csv"
    if fac_path.exists():
        fac = pd.read_csv(fac_path)
        fac_out = fac[["well_id", "DEPT", "Lithofacies_Predicted"]].rename(
            columns={"DEPT": "depth_ft", "Lithofacies_Predicted": "lithofacies"}
        )
        best_row = pd.read_csv(PROJECT_ROOT / "ml" / "output" / "lithofacies_model_comparison.csv").iloc[0]
        fac_out["model_name"] = best_row["model"]
        load_table(engine, fac_out, "lithofacies_predictions")
    else:
        print(f"  skipped — {fac_path} not found. Run ml/lithofacies_classification.py first.")

    print("\nDone. All capstone data sources are now in PostgreSQL.")


if __name__ == "__main__":
    main()
