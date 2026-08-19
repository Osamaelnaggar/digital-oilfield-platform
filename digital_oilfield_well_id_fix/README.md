# Well-ID / Field Harmonization — Digital Oilfield Platform

## The problem

The sidebar error — *"No production rows for this selection/source"* — happens
because the three production sources use three different well-ID schemes,
and none of them fully matched `wells_master_unified.csv`:

| Source file | Legacy well IDs found | Matched master? |
|---|---|---|
| `production_history.csv` (primary pipeline default) | `WELL-001` … `WELL-018` | No — 0 of 18 existed in the master |
| `production.csv` | `WELL-001,002,003,004,006` + `RSH-01,02` | Partial — only the two RSH wells matched |
| `daily_production.csv` (SCADA feed) | `Norht_sea-01/02`, `East_sea-02` (typo'd placeholders), plus `SDB-C01,C02,D01`, `EGB-E01` | Partial — 3 of 7 didn't match |

`wells_master_unified.csv` itself was already correctly built and already
distributes 31 real wells across your five fields (Moghra, Rashida, East
Gebel, North Zahra B, South Dabaa) — it didn't need fixing. The fix was on
the production side: giving every legacy ID a home in that master.

## What was done

1. **`well_id_crosswalk.csv`** — one row per legacy ID → canonical
   `well_id` + `field`. Every WELL-00x, Norht_sea-*, East_sea-*, and B-A0x/B01
   ID found in your data is mapped to an existing master well, chosen to
   fill wells that had zero production coverage (e.g. all 10 Moghra wells,
   Rashida wells RSH-11..17, North Zahra B wells) rather than inventing a
   parallel naming scheme.
   - One new well was added, **EGB-E03** (East Gebel), because `East_sea-02`
     needed a producer and `EGB-E02` is an *Injector* in `wells.csv` —
     assigning oil volumes to an injector would be physically wrong.
   - `B-A01/A02/B01` (the `wells.csv` "SSB" duplicates) are mapped to
     `NZB-A01/A02/B01` since they share identical lat/lon/depth.

2. **`wells_master_canonical.csv`** — `wells_master_unified.csv` plus the
   one new row (EGB-E03). 32 wells total, final distribution:

   | Field | Wells |
   |---|---|
   | Moghra | 10 |
   | Rashida | 13 |
   | East Gebel | 3 |
   | North Zahra B | 3 |
   | South Dabaa | 3 |

3. **Harmonized production files** — same row counts and data as the
   originals, with `well_id` rewritten to the canonical ID, a new `field`
   column added up front, and the original legacy ID preserved in
   `source_well_id` for audit:
   - `production_harmonized.csv` (168 rows, monthly, 2023–2024)
   - `daily_production_harmonized.csv` (210 rows, daily SCADA, Jan 2024)
   - `production_history_harmonized.csv` (6,570 rows, daily well-test, 2025)

4. **`well_id_normalizer.py`** — a small pandas-based module you can drop
   into `etl/load.py` / `integration/load_daily_production.py` so future
   loads apply the same mapping automatically instead of needing a manual
   fix each time. Usage:

   ```python
   from well_id_normalizer import normalize_well_ids
   df = pd.read_csv("production_history.csv")
   df = normalize_well_ids(df, well_id_col="well_id")
   ```

   It reads `well_id_crosswalk.csv` (must sit next to it, or pass a path
   to `load_crosswalk()`), overwrites `well_id` with the canonical ID,
   adds `field`, and keeps the original ID in `source_well_id`. Unmapped
   IDs are dropped with a warning printed to stderr (set
   `drop_unmapped=False` to keep them tagged `field="UNKNOWN"` instead).

   CLI form: `python well_id_normalizer.py production_history.csv well_id out.csv`

## Verification performed

- Row counts match exactly between source and harmonized files (no rows
  dropped: 168/168, 210/210, 6570/6570).
- Every canonical `well_id` appearing in the harmonized files exists in
  `wells_master_canonical.csv` (zero orphans).
- Every legacy ID present in the three source files has a crosswalk entry
  (zero unmapped IDs).
- Every one of the 5 fields now has at least one well with production
  data (previously Moghra and most of Rashida had **none**).

## Next steps for your pipeline

1. Load `wells_master_canonical.csv` as your single wells-dimension table
   (replaces `wells_master_unified.csv`).
2. Point `etl/load.py` and `integration/load_daily_production.py` at the
   `*_harmonized.csv` files, or call `well_id_normalizer.normalize_well_ids()`
   inline right after `pd.read_csv(...)` if you'd rather keep loading the
   raw source files.
3. In Postgres, add a foreign key from `production_daily.well_id` →
   `wells.well_id` — that constraint would have caught this mismatch at
   load time instead of surfacing as an empty sidebar filter.
4. Re-run: `python integration/load_daily_production.py --db-host postgres`
   using the harmonized file, then clear/widen the sidebar well filter.

## Notes / assumptions

This is synthetic demo data, so the WELL-00x → field assignments are a
reasonable, internally-consistent placement (filling wells that had zero
production coverage) rather than a recovery of "true" original identities
— there was no shared key across files to prove physical correspondence.
If you'd rather have WELL-00x map onto *specific* wells (e.g. mirror a
real field layout you're modeling), the crosswalk CSV is a plain lookup
table — edit the `canonical_well_id`/`field` columns and rerun
`harmonize_production.py`.
