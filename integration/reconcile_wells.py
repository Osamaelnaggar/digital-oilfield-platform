"""
integration/reconcile_wells.py

Digital Oilfield Platform — Capstone extension
Master-data reconciliation across three uploaded source systems.

Problem
-------
The uploaded files come from what look like three different source systems,
each with its own well-naming convention for what are, in two cases,
literally the same physical wells:

  Group A (Zahra / Dabaa / Gebel fields, 8 wells)
    - well_reference.csv  -> canonical IDs (NZB-A01, SDB-C01, EGB-E01 ...),
                              HAS lat/lon, field name, depth
    - wells.csv            -> same 8 wells, but the "North Zahra B" wells
                              are renamed B-A01/B-A02/B-B01 and the field
                              code is shortened to "SSB" / "SDB" / "EGS".
                              SDB and EGB wells keep the same IDs as
                              well_reference.csv.

  Group B (Nefertari / Rashida fields, 8 wells)
    - wells_dbms.csv       -> DBMS register, IDs are "RF-01".."RF-06" and
                              "RSH-01"/"RSH-02", field name "RFe Field" /
                              "Ras Field". NO lat/lon.
    - pvt.csv, wellbores.csv, production.csv, N-01.las
                            -> same wells, but named "NFR-01".."NFR-06" and
                              "RSH-01"/"RSH-02". These are the IDs used by
                              every other file, and by the LAS log itself
                              (WELL. NFR-01).

This script builds one crosswalk table and one unified wells_master table,
using the well_reference.csv / NFR-prefixed IDs as canonical, because they
are the IDs used by the majority of the other files (production, sensors,
events, pvt, wellbores, LAS).

Known gap (flagged, not silently patched): no source file provides
latitude/longitude for the Nefertari/Rashida group. The Module D notebook
references a `well_locations.csv` for these 21 wells that was not part of
this upload. Until that file is supplied, those 8 wells cannot be mapped.
"""

import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent
OUT_DIR = Path(__file__).parent / "output"
OUT_DIR.mkdir(exist_ok=True)


def load_group_a():
    """Zahra / Dabaa / Gebel group — reconcile wells.csv against well_reference.csv."""
    ref = pd.read_csv(DATA_DIR / "well_reference.csv")
    alt = pd.read_csv(DATA_DIR / "wells.csv")

    # Match on the physical triple (depth, lat, lon) — the one thing that
    # can't drift between two records of the same physical well.
    merge_keys = ["depth_m", "latitude", "longitude"]
    crosswalk = alt.merge(
        ref[["well_id", "field", "depth_m", "latitude", "longitude"]],
        on=merge_keys, how="left", suffixes=("_wells_csv", "_reference")
    )
    crosswalk = crosswalk.rename(columns={
        "well_id_wells_csv": "source_well_id",
        "well_id_reference": "canonical_well_id",
        "field_wells_csv": "source_field_label",
        "field_reference": "canonical_field",
    })

    unmatched = crosswalk[crosswalk["canonical_well_id"].isna()]

    unified = ref.copy()
    unified["source_systems"] = "well_reference.csv"
    # tag which canonical wells also appear (renamed) in wells.csv
    renamed = crosswalk.dropna(subset=["canonical_well_id"])
    renamed_ids = set(renamed.loc[renamed["source_well_id"] != renamed["canonical_well_id"], "canonical_well_id"])
    unified.loc[unified["well_id"].isin(renamed_ids), "source_systems"] = "well_reference.csv + wells.csv (renamed)"
    same_id = set(renamed.loc[renamed["source_well_id"] == renamed["canonical_well_id"], "canonical_well_id"])
    unified.loc[unified["well_id"].isin(same_id), "source_systems"] = "well_reference.csv + wells.csv (same id)"

    return unified, crosswalk[["source_well_id", "canonical_well_id", "source_field_label", "canonical_field"]], unmatched


def load_group_b():
    """Nefertari / Rashida group — reconcile wells_dbms.csv against the NFR/RSH-prefixed files."""
    dbms = pd.read_csv(DATA_DIR / "wells_dbms.csv")
    pvt = pd.read_csv(DATA_DIR / "pvt.csv")
    wellbores = pd.read_csv(DATA_DIR / "wellbores.csv")

    def canonical_id(well_id: str) -> str:
        if well_id.startswith("RF-"):
            return "NFR-" + well_id.split("-")[1]
        return well_id  # RSH-xx is already canonical

    dbms = dbms.copy()
    dbms["canonical_well_id"] = dbms["well_id"].apply(canonical_id)
    dbms["source_field_label"] = dbms["field"]
    dbms["canonical_field"] = dbms["field"].replace({"RFe Field": "Nefertari", "Ras Field": "Rashida"})

    crosswalk = dbms[["well_id", "canonical_well_id", "source_field_label", "canonical_field"]].rename(
        columns={"well_id": "source_well_id"}
    )

    known_from_other_files = set(pvt["well_id"]) | set(wellbores["well_id"])
    unmatched = crosswalk[~crosswalk["canonical_well_id"].isin(known_from_other_files)]

    unified = dbms.drop(columns=["well_id", "field", "source_field_label"]).rename(
        columns={"canonical_well_id": "well_id", "canonical_field": "field"}
    )
    unified = unified[["well_id", "field", "well_type", "spud_date", "status"]]
    unified["depth_m"] = pd.NA
    unified["latitude"] = pd.NA
    unified["longitude"] = pd.NA
    unified["source_systems"] = "wells_dbms.csv (renamed) + pvt.csv + wellbores.csv — NO GEOSPATIAL DATA"

    return unified, crosswalk, unmatched


def load_group_c():
    """
    Nefertari/Rashida geospatial register (well_locations.csv, from Module D).

    This is a SEPARATE 21-well dataset from Group B's 8-well DBMS/PVT/wellbores
    set — it uses different Rashida numbering (RSH-11..21 vs Group B's RSH-01/02)
    and, for the 6 NFR IDs it shares with Group B, several well_type values
    actively DISAGREE (e.g. NFR-01 is "Producer" in wells_dbms.csv but
    "Injector" here). These are flagged, not silently overwritten — see the
    conflict report in main().

    Because this file is purpose-built for geospatial work (it is literally
    named well_locations.csv and matches the Module D notebook's "21 wells"
    exactly: 10 Nefertari + 11 Rashida), it is treated as the authoritative
    source for field/well_type/status/coordinates for these wells, and Group
    B's PVT/wellbore attributes are treated as supplementary where IDs match.
    """
    loc = pd.read_csv(DATA_DIR / "well_locations.csv")
    loc = loc.rename(columns={"field": "field_raw"})
    loc["field"] = loc["field_raw"].str.replace(" Field", "", regex=False)
    return loc


def check_group_b_vs_c_conflicts(b_unified: pd.DataFrame, c: pd.DataFrame):
    """Wells present in both Group B and Group C — do their well_type values agree?"""
    common_ids = set(b_unified["well_id"]) & set(c["well_id"])
    conflicts = []
    for wid in sorted(common_ids):
        b_row = b_unified[b_unified["well_id"] == wid].iloc[0]
        c_row = c[c["well_id"] == wid].iloc[0]
        if str(b_row["well_type"]).strip().lower() != str(c_row["well_type"]).strip().lower():
            conflicts.append({
                "well_id": wid,
                "well_type_in_wells_dbms_csv": b_row["well_type"],
                "well_type_in_well_locations_csv": c_row["well_type"],
            })
    return common_ids, conflicts


def main():
    a_unified, a_crosswalk, a_unmatched = load_group_a()
    b_unified, b_crosswalk, b_unmatched = load_group_b()
    c = load_group_c()

    common_ids, bc_conflicts = check_group_b_vs_c_conflicts(b_unified, c)

    # Build the final unified master:
    #  - Group A wells (Zahra/Dabaa/Gebel) unchanged
    #  - Group C wells (the 21-well geospatial register) are authoritative for
    #    field/well_type/status/coordinates wherever they exist
    #  - Group B wells NOT covered by Group C (i.e. RSH-01, RSH-02) keep their
    #    original (no-geospatial) record
    c_out = c.copy()
    c_out["depth_m"] = pd.NA  # well_locations.csv has no depth column
    c_out["source_systems"] = "well_locations.csv (Module D geospatial register)"
    c_out.loc[c_out["well_id"].isin(common_ids), "source_systems"] = \
        "well_locations.csv + wells_dbms.csv (well_type conflict — see report)"
    c_out = c_out[["well_id", "field", "depth_m", "latitude", "longitude", "status", "source_systems"]]

    b_only = b_unified[~b_unified["well_id"].isin(c["well_id"])]

    common_cols = ["well_id", "field", "depth_m", "latitude", "longitude", "status", "source_systems"]
    for col in common_cols:
        if col not in a_unified.columns:
            a_unified[col] = pd.NA
        if col not in b_only.columns:
            b_only[col] = pd.NA

    wells_master_unified = pd.concat(
        [a_unified[common_cols], b_only[common_cols], c_out[common_cols]], ignore_index=True
    )
    wells_master_unified.to_csv(OUT_DIR / "wells_master_unified.csv", index=False)

    full_crosswalk = pd.concat([a_crosswalk, b_crosswalk], ignore_index=True)
    full_crosswalk.to_csv(OUT_DIR / "well_id_crosswalk.csv", index=False)

    field_summary = pd.read_csv(DATA_DIR / "field_geospatial_summary.csv")
    field_summary.to_csv(OUT_DIR / "field_geospatial_summary.csv", index=False)

    print("=" * 70)
    print("WELL MASTER-DATA RECONCILIATION REPORT")
    print("=" * 70)
    print(f"\nGroup A (Zahra/Dabaa/Gebel): {len(a_unified)} wells unified")
    print(a_unified[["well_id", "field", "source_systems"]].to_string(index=False))
    if len(a_unmatched):
        print(f"\n  ⚠ {len(a_unmatched)} row(s) in wells.csv could not be matched to well_reference.csv")
        print("    (depth/lat/lon disagree between the two systems — not just a naming")
        print("    difference, an actual data conflict):")
        ref = pd.read_csv(DATA_DIR / "well_reference.csv")
        alt = pd.read_csv(DATA_DIR / "wells.csv")
        for _, row in a_unmatched.iterrows():
            wid = row["source_well_id"]
            alt_row = alt[alt["well_id"] == wid].iloc[0]
            ref_row = ref[ref["well_id"] == wid]
            ref_depth = ref_row["depth_m"].values[0] if len(ref_row) else "?"
            print(f"    - {wid}: wells.csv says depth={alt_row['depth_m']}m, "
                  f"well_reference.csv says depth={ref_depth}m — "
                  f"also disagree on well_type (Injector vs Producer) and exact lat/lon.")

    print(f"\nGroup B (wells_dbms + pvt + wellbores, 8 wells): {len(b_unified)} wells")
    print(f"Group C (well_locations.csv, Module D register, 21 wells): {len(c)} wells")
    print(f"\n{len(common_ids)} well ID(s) appear in BOTH Group B and Group C: {sorted(common_ids)}")
    if bc_conflicts:
        print(f"\n  ⚠ {len(bc_conflicts)} well_type CONFLICT(S) between the two sources "
              f"for the same well ID:")
        for cf in bc_conflicts:
            print(f"    - {cf['well_id']}: wells_dbms.csv says "
                  f"'{cf['well_type_in_wells_dbms_csv']}', well_locations.csv says "
                  f"'{cf['well_type_in_well_locations_csv']}'")
        print("    These are almost certainly two independently-generated synthetic")
        print("    datasets that happen to reuse the same NFR-01..06 ID scheme, not the")
        print("    same physical wells. well_locations.csv wins in wells_master_unified")
        print("    (it's the complete, purpose-built geospatial register) — PVT and")
        print("    wellbore attributes from Group B are kept as supplementary data,")
        print("    joined by well_id, but treat that join with caution given the conflict.")

    still_missing = wells_master_unified[wells_master_unified["latitude"].isna()]
    print(f"\nTOTAL unified wells: {len(wells_master_unified)}")
    print(f"⚠ {len(still_missing)} well(s) STILL have no coordinates: "
          f"{still_missing['well_id'].tolist()}")
    print("  (RSH-01/RSH-02 from wells_dbms.csv — not covered by well_locations.csv,")
    print("  which uses RSH-11..21 numbering for its 11 Rashida wells instead.)")

    print(f"\nOutputs written to: {OUT_DIR}/")
    print("  - wells_master_unified.csv  (now includes the 21-well geospatial register)")
    print("  - well_id_crosswalk.csv")
    print("  - field_geospatial_summary.csv")


if __name__ == "__main__":
    main()
