# ==========================================================
# FILE: etl/email_ingestion.py
# ==========================================================

import pandas as pd
from pathlib import Path
import shutil
from datetime import datetime

# ==========================================================
# PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

EMAIL_LOG_PATH = PROJECT_ROOT / "data" / "email_simulation" / "email_log.csv"

INCOMING_DIR = PROJECT_ROOT / "data" / "incoming"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

INGESTION_LOG_PATH = PROCESSED_DIR / "email_ingestion_log.csv"

INCOMING_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================================
# LOAD EMAIL LOG
# ==========================================================

def load_email_log():

    if not EMAIL_LOG_PATH.exists():
        raise FileNotFoundError(f"Email log not found: {EMAIL_LOG_PATH}")

    df = pd.read_csv(EMAIL_LOG_PATH)

    df["email_date"] = pd.to_datetime(df["email_date"])

    return df


# ==========================================================
# CHECK IF EMAIL ALREADY PROCESSED
# ==========================================================

def load_processed_emails():

    if INGESTION_LOG_PATH.exists():
        return pd.read_csv(INGESTION_LOG_PATH)

    return pd.DataFrame(columns=[
        "email_date",
        "attachment",
        "status",
        "processed_at"
    ])


# ==========================================================
# SAVE INGESTION LOG
# ==========================================================

def save_log(df):

    df.to_csv(INGESTION_LOG_PATH, index=False)


# ==========================================================
# INGEST EMAILS
# ==========================================================

def ingest_emails():

    emails = load_email_log()

    processed = load_processed_emails()

    processed_files = set(processed["attachment"].values)

    new_logs = []

    print("\n====================================")
    print("EMAIL INGESTION STARTED")
    print("====================================\n")

    for _, row in emails.iterrows():

        attachment = row["attachment"]

        # Skip already processed emails
        if attachment in processed_files:
            continue

        file_path = INCOMING_DIR / attachment

        # Validate file existence
        if not file_path.exists():

            print(f"[WARNING] Missing file: {attachment}")

            new_logs.append({
                "email_date": row["email_date"],
                "attachment": attachment,
                "status": "FAILED - FILE NOT FOUND",
                "processed_at": datetime.now()
            })

            continue

        # Simulate ingestion success
        print(f"[OK] Ingesting: {attachment}")

        new_logs.append({
            "email_date": row["email_date"],
            "attachment": attachment,
            "status": "SUCCESS",
            "processed_at": datetime.now()
        })

        # Optional: archive step (simulate moving file)
        archive_path = INCOMING_DIR / "archive"
        archive_path.mkdir(exist_ok=True)

        shutil.copy(file_path, archive_path / attachment)

    # ======================================================
    # SAVE LOG
    # ======================================================

    log_df = pd.DataFrame(new_logs)

    if INGESTION_LOG_PATH.exists():
        existing = pd.read_csv(INGESTION_LOG_PATH)
        log_df = pd.concat([existing, log_df], ignore_index=True)

    save_log(log_df)

    print("\n====================================")
    print("INGESTION COMPLETED")
    print(f"New Records: {len(new_logs)}")
    print("====================================\n")


# ==========================================================
# MAIN EXECUTION
# ==========================================================

if __name__ == "__main__":

    ingest_emails()