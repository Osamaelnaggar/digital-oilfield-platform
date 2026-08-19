# ==========================================================
# FILE:
# data_generator/generate_synthetic_oilfield_data.py
# ==========================================================

import pandas as pd
import numpy as np
from pathlib import Path
from faker import Faker
from datetime import datetime, timedelta

# ==========================================================
# CONFIGURATION
# ==========================================================

np.random.seed(42)

fake = Faker()

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INCOMING_FOLDER = PROJECT_ROOT / "data" / "incoming"
SYNTHETIC_FOLDER = PROJECT_ROOT / "data" / "synthetic"
EMAIL_FOLDER = PROJECT_ROOT / "data" / "email_simulation"

INCOMING_FOLDER.mkdir(parents=True, exist_ok=True)
SYNTHETIC_FOLDER.mkdir(parents=True, exist_ok=True)
EMAIL_FOLDER.mkdir(parents=True, exist_ok=True)

# ==========================================================
# WELL MASTER
# ==========================================================

WELLS = [
    "WELL-001",
    "WELL-002",
    "WELL-003",
    "WELL-004",
    "WELL-005",
    "WELL-006",
    "WELL-007",
    "WELL-008",
    "WELL-009",
    "WELL-010",
    "WELL-011",
    "WELL-012",
    "WELL-013",
    "WELL-014",
    "WELL-015",
    "WELL-016",
    "WELL-017",
    "WELL-018"
]

FIELDS = [
    "NORTH_FIELD",
    "SOUTH_FIELD",
    "EAST_FIELD"
]

RESERVOIRS = [
    "SAND_A",
    "SAND_B",
    "CARBONATE_A"
]

COMPLETIONS = [
    "ESP",
    "NATURAL_FLOW",
    "GAS_LIFT"
]

# ==========================================================
# CREATE MASTER TABLE
# ==========================================================

master_records = []

for well in WELLS:

    master_records.append({
        "well_id": well,
        "well_name": well,
        "field_name": np.random.choice(FIELDS),
        "reservoir": np.random.choice(RESERVOIRS),
        "completion_type": np.random.choice(COMPLETIONS)
    })

master_df = pd.DataFrame(master_records)

master_path = SYNTHETIC_FOLDER / "wells_master.xlsx"

master_df.to_excel(master_path, index=False)

print(f"Saved: {master_path}")

# ==========================================================
# DAILY PRODUCTION GENERATION
# ==========================================================

start_date = datetime(2025, 1, 1)

days = 365

history = []

email_records = []

for day in range(days):

    current_date = start_date + timedelta(days=day)

    daily_records = []

    for well in WELLS:

        # -----------------------------------
        # DECLINE CURVE
        # -----------------------------------

        initial_oil = np.random.uniform(800, 2000)

        decline_factor = np.exp(-0.0009 * day)

        oil_rate = initial_oil * decline_factor

        oil_rate += np.random.normal(0, 30)

        oil_rate = max(oil_rate, 50)

        # -----------------------------------
        # WATER CUT INCREASE
        # -----------------------------------

        water_cut = min(
            0.75,
            0.10 + day * 0.0015 + np.random.normal(0, 0.02)
        )

        water_rate = oil_rate * water_cut

        # -----------------------------------
        # GAS
        # -----------------------------------

        gas_rate = oil_rate * np.random.uniform(3, 8)

        # -----------------------------------
        # FLOW TIME
        # -----------------------------------

        flow_time = np.random.uniform(18, 24)

        # Random downtime

        if np.random.rand() < 0.03:
            flow_time = np.random.uniform(0, 10)

        # -----------------------------------
        # PRESSURES
        # -----------------------------------

        tubing_pressure = np.random.uniform(800, 2500)

        casing_pressure = tubing_pressure * np.random.uniform(
            0.6,
            0.9
        )

        choke = np.random.choice(
            [16, 20, 24, 28, 32, 36, 40]
        )

        row = {
            "report_date": current_date.date(),
            "well_id": well,
            "flow_time": round(flow_time, 2),
            "oil_bpd": round(oil_rate, 2),
            "water_bpd": round(water_rate, 2),
            "gas_mscfd": round(gas_rate, 2),
            "choke_size": choke,
            "tubing_pressure": round(
                tubing_pressure,
                2
            ),
            "casing_pressure": round(
                casing_pressure,
                2
            )
        }

        daily_records.append(row)

        history.append(row)

    # =====================================================
    # SAVE DAILY EXCEL
    # =====================================================

    daily_df = pd.DataFrame(daily_records)

    excel_file = (
        INCOMING_FOLDER /
        f"PROD_REPORT_{current_date.strftime('%Y-%m-%d')}.xlsx"
    )

    with pd.ExcelWriter(
            excel_file,
            engine="openpyxl") as writer:

        daily_df.to_excel(
            writer,
            sheet_name="Prod. Wells",
            index=False
        )

    # =====================================================
    # EMAIL SIMULATION
    # =====================================================

    email_records.append({
        "email_date": current_date,
        "sender": "field.office@oilfield.com",
        "subject":
            f"Daily Production Report "
            f"{current_date.strftime('%Y-%m-%d')}",
        "attachment":
            excel_file.name
    })

    if day % 50 == 0:
        print(
            f"Generated "
            f"{current_date.strftime('%Y-%m-%d')}"
        )

# ==========================================================
# SAVE HISTORY
# ==========================================================

history_df = pd.DataFrame(history)

history_csv = (
    SYNTHETIC_FOLDER /
    "production_history.csv"
)

history_df.to_csv(
    history_csv,
    index=False
)

print(f"Saved: {history_csv}")

# ==========================================================
# SAVE EMAIL LOG
# ==========================================================

email_df = pd.DataFrame(email_records)

email_log = (
    EMAIL_FOLDER /
    "email_log.csv"
)

email_df.to_csv(
    email_log,
    index=False
)

print(f"Saved: {email_log}")

# ==========================================================
# SUMMARY
# ==========================================================

print("\n==============================")
print("DIGITAL OILFIELD DATA CREATED")
print("==============================")
print(f"Wells: {len(WELLS)}")
print(f"Days : {days}")
print(
    f"Records: {len(history_df):,}"
)
print("==============================")