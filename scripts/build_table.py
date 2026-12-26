"""Build the model table for all 33 districts and check its shape.

    python scripts/build_table.py      (needs check_gefs.py, add_imerg.py and get_etopo.py first)

2010-2019 rows are built the same way but nothing about them is modelled, compared or plotted.
"""
from __future__ import annotations

import calendar
from concurrent.futures import ProcessPoolExecutor

import geopandas as gpd
import pandas as pd

from kerala_rain.config import HELPERS, KERALA, SEASON_MONTHS
from kerala_rain.districts import cell_table, study_districts
from kerala_rain.gefs import load_year_file
from kerala_rain.imerg import BOTH_FILE
from kerala_rain.model_table import KEYS, TABLE_FILE, build_table
from kerala_rain.observations import BOUNDARY_FILE, GRID_LATS, GRID_LONS, ROOT, YEARS
from kerala_rain.terrain import load_etopo, terrain_table

REPORTS = ROOT / "reports"
WORKERS = 4
KNOWN_LOST_DAYS = 1  # rain day 2006-09-17: its lead 2 start, 2006-09-15, is the known source gap


def expected_rows() -> int:
    days = sum(calendar.monthrange(2001, m)[1] for m in SEASON_MONTHS)
    districts = len(KERALA) + sum(len(names) for names in HELPERS.values())
    rows = (days * len(YEARS) - KNOWN_LOST_DAYS) * districts
    print(f"Expected rows: ({days} days x {len(YEARS)} years - {KNOWN_LOST_DAYS} lost day) x {districts} districts = {rows}")
    return rows


def main() -> None:
    shapes = study_districts(gpd.read_file(BOUNDARY_FILE))
    cells = cell_table(shapes, GRID_LATS, GRID_LONS)
    terrain = terrain_table(shapes, load_etopo())
    terrain.to_csv(REPORTS / "terrain.csv", index=False, float_format="%.2f")
    print(terrain.sort_values("elev_mean_m").round(1).to_string(index=False))

    with ProcessPoolExecutor(WORKERS) as pool:  # reading the files is the slow part
        table, dropped = build_table(pool.map(load_year_file, YEARS), pd.read_parquet(BOTH_FILE), cells, terrain)

    want = expected_rows()
    print(f"Real rows: {len(table)}; dropped for a missing main forecast: {len(dropped)}, "
          f"rain days {sorted(set(dropped['target_label'].dt.strftime('%Y-%m-%d')))}")
    repeated = int(table.duplicated(["init_date", "state", "district"]).sum() + table.duplicated(["target_label", "state", "district"]).sum())
    print(f"Duplicate keys: {repeated}")
    if len(table) != want or repeated:
        raise SystemExit("STOP: the row count or the keys are wrong")
    part = TABLE_FILE.with_name(TABLE_FILE.name + ".part")
    table.to_parquet(part, index=False)
    part.replace(TABLE_FILE)

    missing = table.isna().sum().rename("missing").rename_axis("column").reset_index()
    missing.to_csv(REPORTS / "model_table_missing.csv", index=False)
    print(f"{table.shape[1]} columns. Missing values:\n{missing[missing['missing'] > 0].to_string(index=False)}")
    lost = table[table.isna().any(axis=1)]
    print("Rain days with a missing value:", sorted(set(lost["target_label"].dt.strftime("%Y-%m-%d"))))
    dropped[list(KEYS)].to_csv(REPORTS / "model_table_dropped.csv", index=False)


if __name__ == "__main__":
    main()
