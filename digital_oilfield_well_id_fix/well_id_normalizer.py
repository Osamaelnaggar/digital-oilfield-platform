"""
well_id_normalizer.py
----------------------
Drop-in helper for the digital-oilfield ETL pipeline (etl/load.py,
integration/load_daily_production.py) that resolves every legacy well-ID
scheme found across the three production sources onto ONE canonical
well_id + field, matching wells_master_canonical.csv.

Why this exists
----------------
The three production sources use different well-ID schemes:
  * Primary pipeline (etl/load.py default load)      -> WELL-001..018
  * SCADA feed (daily_production.csv)                -> Norht_sea-01/02,
                                                          East_sea-02,
                                                          SDB-*, EGB-E01
  * Nefertari/Rashida feed                            -> NFR-*, RSH-*
None of these joined cleanly to the wells master, which is why the app's
well filter in the sidebar returned "No production rows for this
selection/source." This module normalizes all three onto the same
well_id space so a single sidebar filter works across every source.

Usage
-----
    import pandas as pd
    from well_id_normalizer import normalize_well_ids

    df = pd.read_csv("production_history.csv")
    df = normalize_well_ids(df, well_id_col="well_id")
    # df now has canonical `well_id`, a new `field` column, and the
    # original id preserved in `source_well_id`.

Or from the command line:
    python well_id_normalizer.py production_history.csv well_id out.csv
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

CROSSWALK_FILE = Path(__file__).with_name("well_id_crosswalk.csv")


def load_crosswalk(path: Path = CROSSWALK_FILE) -> dict:
    """Return {legacy_well_id: (canonical_well_id, field)}."""
    mapping = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            mapping[row["legacy_well_id"]] = (row["canonical_well_id"], row["field"])
    return mapping


CROSSWALK = load_crosswalk()


def normalize_well_ids(df, well_id_col: str = "well_id", drop_unmapped: bool = True):
    """
    Normalize a pandas DataFrame's well-ID column to canonical IDs.

    Adds/overwrites:
      - well_id  : canonical ID (e.g. NFR-01)
      - field    : field name
      - source_well_id : original legacy ID, kept for audit

    Rows whose legacy ID is not in the crosswalk are dropped (and logged
    to stderr) unless drop_unmapped=False, in which case they pass
    through with field="UNKNOWN" and well_id unchanged.
    """
    import pandas as pd  # local import so this module has no hard pandas dependency at import time

    df = df.copy()
    df["source_well_id"] = df[well_id_col]

    canonical, field = [], []
    unmapped = set()
    for legacy_id in df[well_id_col]:
        if legacy_id in CROSSWALK:
            c, f = CROSSWALK[legacy_id]
        else:
            unmapped.add(legacy_id)
            c, f = (None, "UNKNOWN") if drop_unmapped else (legacy_id, "UNKNOWN")
        canonical.append(c)
        field.append(f)

    df[well_id_col] = canonical
    df["field"] = field

    if unmapped:
        print(f"[well_id_normalizer] WARNING: {len(unmapped)} unmapped well id(s): "
              f"{sorted(unmapped)}", file=sys.stderr)

    if drop_unmapped:
        df = df[df[well_id_col].notna()].reset_index(drop=True)

    return df


def _cli():
    if len(sys.argv) != 4:
        print("Usage: python well_id_normalizer.py <input.csv> <well_id_column> <output.csv>")
        sys.exit(1)
    import pandas as pd
    src, col, out = sys.argv[1], sys.argv[2], sys.argv[3]
    df = pd.read_csv(src)
    df = normalize_well_ids(df, well_id_col=col)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} normalized rows to {out}")


if __name__ == "__main__":
    _cli()
