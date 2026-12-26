"""Turn the hour 39 fields into three features a district and check them. No model is involved.

    python scripts/build_extra.py      (run get_extra.py until it says DONE)
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import partial

import geopandas as gpd
import numpy as np
import pandas as pd
from get_extra import WANTED

from kerala_rain.baselines import load_development_rows
from kerala_rain.config import SEED
from kerala_rain.districts import cell_table, study_districts
from kerala_rain.extra_fields import (
    EXTRA_FEATURES,
    EXTRA_GAPS,
    FIELDS,
    district_features,
    extra_path,
    fetch_extra,
    join_features,
    load_extra,
)
from kerala_rain.gefs import problem_in
from kerala_rain.observations import BOUNDARY_FILE, GRID_LATS, GRID_LONS, ROOT

FEATURES_FILE = ROOT / "data" / "interim" / "extra_features.parquet"
REPORTS = ROOT / "reports"
WORKERS = 6
HAVE = [i for i in WANTED if i not in EXTRA_GAPS]
AGAIN = 5  # dates downloaded a second time and compared exactly


def one_date(cells: pd.DataFrame, init) -> pd.DataFrame:
    problem = problem_in(extra_path(init), lambda: load_extra(init))
    if problem:
        raise SystemExit(f"STOP: {init} is {problem}. Run get_extra.py again")
    return district_features(load_extra(init), cells)


def main() -> None:
    cells = cell_table(study_districts(gpd.read_file(BOUNDARY_FILE)), GRID_LATS, GRID_LONS)
    cells = cells[cells["state"] == "Kerala"]
    with ProcessPoolExecutor(WORKERS) as pool:
        made = pd.concat(pool.map(partial(one_date, cells), HAVE, chunksize=20), ignore_index=True)
    table, _ = load_development_rows()
    joined, dropped = join_features(table, made)
    print(f"Feature rows: {len(made)} = {len(HAVE)} starts x 14 districts: {len(made) == 14 * len(HAVE)}; model rows {len(table)}, "
          f"kept {len(joined)}, dropped for a source gap {len(dropped)}")
    if len(made) != 14 * len(HAVE) or len(dropped) != 14 * len(EXTRA_GAPS):
        raise SystemExit("STOP: the row counts are wrong")
    dropped[["init_date", "target_label", "year", "state", "district", "imd_max_mm", "imerg_max_mm"]].to_csv(REPORTS / "extra_dropped.csv", index=False, float_format="%.2f")
    yearly = joined.groupby("year")[list(EXTRA_FEATURES)].agg(["min", "mean", "max"])
    yearly.columns = ["_".join(c) for c in yearly.columns]
    yearly.reset_index().to_csv(REPORTS / "extra_yearly_checks.csv", index=False, float_format="%.3f")
    print(yearly.round(1).to_string())
    for init in np.random.default_rng(SEED).choice(HAVE, AGAIN, replace=False):
        new, old = fetch_extra(init), load_extra(init)
        if not all(np.array_equal(new[n], old[n]) for n in FIELDS):
            raise SystemExit(f"STOP: {init} differs when downloaded again")
        print(f"{init} downloaded again: identical")
    made.to_parquet(FEATURES_FILE, index=False)


if __name__ == "__main__":
    main()
