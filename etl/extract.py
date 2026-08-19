# PURPOSE

# This is the core extraction engine of the Digital Oilfield platform.

# REPLACED (see digital_oilfield_well_id_fix/ and the Volve data-swap that
# followed it): this used to glob synthetic "daily Excel production report"
# files out of data/incoming/*.xlsx, each with a fabricated "Prod. Wells"
# sheet. It now reads the ONE real source file instead — Equinor's public
# Volve field dataset (Volove Data North Sea/Production_data/Volve
# production data.xlsx, sheet "Daily Production Data") — and maps its real
# columns onto the same REQUIRED_COLUMNS contract transform.py and load.py
# already expect, so neither of those two files needed to change at all.

# Responsibilities
# Reads the real Volve daily production workbook
# Standardizes column names onto the platform's existing schema
# Converts real units (Sm3 -> bbl / Mscf, bar -> psi) — not synthetic data,
# just unit conversion
# Validates schema consistency
# Logs extraction status
# INPUT
# Volove Data North Sea/Production_data/Volve production data.xlsx
# (mounted into the Airflow containers — see docker/docker-compose.yml)
# OUTPUT
# data/processed/staging_production.parquet


# ==========================================================
# FILE: etl/extract.py
# ==========================================================

import pandas as pd
from pathlib import Path
import logging
from datetime import datetime

# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
STAGING_FILE = PROCESSED_DIR / "staging_production.parquet"

VOLVE_SOURCE_FILE = (PROJECT_ROOT / "Volove Data North Sea" / "Production_data"
                      / "Volve production data.xlsx")
VOLVE_SHEET = "Daily Production Data"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Real-unit conversions (NOT synthetic data — the source reports oil/water in
# Sm3, gas in Sm3, pressure in bar; the rest of the platform expects
# bbl / Mscf / psi).
SM3_TO_BBL = 6.28981
SM3_TO_MSCF = 35.3147 / 1000.0
BAR_TO_PSI = 14.5038

# ==========================================================
# LOGGING
# ==========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger("EXTRACT_ENGINE")

# ==========================================================
# VALIDATE REQUIRED COLUMNS
# (unchanged contract — transform.py / load.py read these exact names)
# ==========================================================

REQUIRED_COLUMNS = [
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

def validate_schema(df: pd.DataFrame, file_name: str):

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]

    if missing:
        logger.warning(f"[SCHEMA ISSUE] {file_name} missing columns: {missing}")
        return False

    return True

# ==========================================================
# EXTRACT THE REAL VOLVE WORKBOOK
# ==========================================================

def extract_volve_file(file_path: Path) -> pd.DataFrame | None:
    """Reads the real Volve 'Daily Production Data' sheet and maps its
    columns onto the platform's existing REQUIRED_COLUMNS contract, keeping
    the real extra fields (well type, flow kind, real downhole/wellhead
    pressure & temperature) alongside them so nothing real is thrown away."""

    try:
        df = pd.read_excel(file_path, sheet_name=VOLVE_SHEET)

        mapped = pd.DataFrame({
            "report_date": pd.to_datetime(df["DATEPRD"]),
            # NPD_WELL_BORE_NAME is the clean, official wellbore name
            # (e.g. "15/9-F-1 C") — WELL_BORE_CODE ("NO 15/9-F-1 C") is kept
            # alongside for audit only.
            "well_id": df["NPD_WELL_BORE_NAME"],
            "source_well_bore_code": df["WELL_BORE_CODE"],
            "field": "VOLVE",
            "flow_time": df["ON_STREAM_HRS"],
            "oil_bpd": df["BORE_OIL_VOL"] * SM3_TO_BBL,
            "water_bpd": df["BORE_WAT_VOL"] * SM3_TO_BBL,
            "gas_mscfd": df["BORE_GAS_VOL"] * SM3_TO_MSCF,
            "choke_size": df["AVG_CHOKE_SIZE_P"],
            "tubing_pressure": df["AVG_DP_TUBING"] * BAR_TO_PSI,
            "casing_pressure": df["AVG_ANNULUS_PRESS"] * BAR_TO_PSI,
            # Real extras — not part of the required contract, but real and
            # useful downstream (e.g. the dashboard's Pressure/SCADA tab).
            "downhole_pressure_psi": df["AVG_DOWNHOLE_PRESSURE"] * BAR_TO_PSI,
            "downhole_temp_c": df["AVG_DOWNHOLE_TEMPERATURE"],
            "whp_psi": df["AVG_WHP_P"] * BAR_TO_PSI,
            "wht_c": df["AVG_WHT_P"],
            "well_type": df["WELL_TYPE"],
            "flow_kind": df["FLOW_KIND"],
        })

        mapped["source_file"] = file_path.name
        mapped["extracted_at"] = datetime.now()

        if not validate_schema(mapped, file_path.name):
            logger.warning(f"Skipping file due to schema issue: {file_path.name}")
            return None

        return mapped

    except Exception as e:

        logger.error(f"Failed to extract {file_path.name}: {str(e)}")
        return None

# ==========================================================
# MAIN EXTRACTION PIPELINE
# ==========================================================

def run_extraction():

    logger.info("====================================")
    logger.info("EXTRACTION PIPELINE STARTED (real Volve data)")
    logger.info("====================================")

    if not VOLVE_SOURCE_FILE.exists():
        logger.error(f"Volve source file not found: {VOLVE_SOURCE_FILE}")
        return None

    logger.info(f"Processing file: {VOLVE_SOURCE_FILE.name}")

    final_df = extract_volve_file(VOLVE_SOURCE_FILE)

    if final_df is None:
        logger.error("No valid data extracted")
        return None

    # ======================================================
    # SAVE STAGING DATA
    # ======================================================

    final_df.to_parquet(STAGING_FILE, index=False)

    logger.info("====================================")
    logger.info("EXTRACTION COMPLETED")
    logger.info(f"Rows extracted  : {len(final_df):,}")
    logger.info(f"Wells           : {final_df['well_id'].nunique()}")
    logger.info(f"Date range      : {final_df['report_date'].min()} -> {final_df['report_date'].max()}")
    logger.info(f"Output saved    : {STAGING_FILE}")
    logger.info("====================================")

    return final_df

# ==========================================================
# EXECUTION ENTRY
# ==========================================================

if __name__ == "__main__":

    run_extraction()
