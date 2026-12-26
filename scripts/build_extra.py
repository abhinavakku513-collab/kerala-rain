"""Turn the hour 39 fields into three features a district and check them. No model is involved.

    python scripts/build_extra.py                 2000-2009 (run get_extra.py until it says DONE)
    python scripts/build_extra.py --test-years    2010-2019, into its own file. Reads start dates and places, never the rain
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import geopandas as gpd
import numpy as np
import pandas as pd
from get_extra import WANTED, WANTED_TEST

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
from kerala_rain.model_table import TABLE_FILE
from kerala_rain.observations import BOUNDARY_FILE, GRID_LATS, GRID_LONS, ROOT
from kerala_rain.splits import TEST_YEARS

FEATURES_FILE, FEATURES_TEST = (ROOT / "data" / "interim" / name for name in ("extra_features.parquet", "extra_features_2010_2019.parquet"))
REPORTS = ROOT / "reports"
WORKERS = 6
AGAIN = 5  # dates downloaded a second time and compared exactly


def one_date(cells: pd.DataFrame, init) -> pd.DataFrame:
    problem = problem_in(extra_path(init), lambda: load_extra(init))
    if problem:
        raise SystemExit(f"STOP: {init} is {problem}. Run get_extra.py again")
    return district_features(load_extra(init), cells)


def model_rows(test_years: bool) -> pd.DataFrame:
    """Kerala rows the features must cover. For 2010-2019 the observed rain is not even read from disk."""
    if not test_years:
        return load_development_rows()[0]
    keys = pd.read_parquet(TABLE_FILE, columns=["init_date", "target_label", "year", "state", "district"], filters=[("year", "in", list(TEST_YEARS)), ("state", "==", "Kerala")])
    return keys.reset_index(drop=True)


def main() -> None:
    test_years = "--test-years" in sys.argv
    wanted, out, tag = (WANTED_TEST, FEATURES_TEST, "_2010_2019") if test_years else (WANTED, FEATURES_FILE, "")
    have, gaps = [i for i in wanted if i not in EXTRA_GAPS], sum(i in EXTRA_GAPS for i in wanted)
    cells = cell_table(study_districts(gpd.read_file(BOUNDARY_FILE)), GRID_LATS, GRID_LONS)
    cells = cells[cells["state"] == "Kerala"]
    with ProcessPoolExecutor(WORKERS) as pool:
        made = pd.concat(pool.map(partial(one_date, cells), have, chunksize=20), ignore_index=True)
    table = model_rows(test_years)
    joined, dropped = join_features(table, made)
    print(f"Feature rows: {len(made)} = {len(have)} starts x 14 districts: {len(made) == 14 * len(have)}; model rows {len(table)}, "
          f"kept {len(joined)}, dropped for a source gap {len(dropped)}")
    if len(made) != 14 * len(have) or len(dropped) != 14 * gaps:
        raise SystemExit("STOP: the row counts are wrong")
    shown = ["init_date", "target_label", "year", "state", "district", "imd_max_mm", "imerg_max_mm"]
    dropped[[c for c in shown if c in dropped]].to_csv(REPORTS / f"extra_dropped{tag}.csv", index=False, float_format="%.2f")
    yearly = joined.groupby("year")[list(EXTRA_FEATURES)].agg(["min", "mean", "max"])
    yearly.columns = ["_".join(c) for c in yearly.columns]
    yearly.reset_index().to_csv(REPORTS / f"extra_yearly_checks{tag}.csv", index=False, float_format="%.3f")
    print(yearly.round(1).to_string())
    for init in np.random.default_rng(SEED).choice(have, AGAIN, replace=False):
        new, old = fetch_extra(init), load_extra(init)
        if not all(np.array_equal(new[n], old[n]) for n in FIELDS):
            raise SystemExit(f"STOP: {init} differs when downloaded again")
        print(f"{init} downloaded again: identical")
    made.to_parquet(out, index=False)


if __name__ == "__main__":
    main()
