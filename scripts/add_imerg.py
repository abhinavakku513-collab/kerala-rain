"""Check the IMERG months, add them to the daily district table, and run the shift test.

Only observed rain is used, no model. 2010-2019 is used for data and date checks alone.

    python scripts/add_imerg.py        (run get_imerg.py and check_imd.py first)
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

from kerala_rain.config import SEASON_MONTHS
from kerala_rain.districts import cell_table, study_districts
from kerala_rain.imerg import BOTH_FILE, add_imerg, load_month, to_imd_cells
from kerala_rain.observations import (
    BOUNDARY_FILE,
    DAILY_FILE,
    GRID_LATS,
    GRID_LONS,
    ROOT,
    YEARS,
    district_daily,
)

WORKERS = 4
SHIFTS = (-2, -1, 0, 1, 2)
CHECKS = ROOT / "reports" / "imerg_yearly_checks.csv"
SHIFT_FILE = ROOT / "reports" / "imerg_shift_test.csv"


def shift_correlations(imerg: pd.Series, imd: pd.Series, dates: pd.DatetimeIndex) -> dict[int, float]:
    """Correlate IMERG on label D with IMD on label D + shift. Shift 0 should be highest."""
    a = imerg.reindex(dates).to_numpy()
    out = {}
    for shift in SHIFTS:
        b = imd.reindex(dates + pd.Timedelta(days=shift)).to_numpy()
        ok = ~(np.isnan(a) | np.isnan(b))
        out[shift] = float(np.corrcoef(a[ok], b[ok])[0, 1])
    return out


def shift_table(both: pd.DataFrame) -> pd.DataFrame:
    """June-September: Kerala average for all years, dev years and each year, then each district."""
    k = both[both["state"] == "Kerala"]
    kerala = k.groupby("imd_label")[["imerg_mean_mm", "rain_mean_mm"]].mean()
    days = kerala.index[kerala.index.month.isin(SEASON_MONTHS)]
    groups = {"Kerala average, 2000-2019": (kerala, days), "Kerala average, 2000-2009": (kerala, days[days.year < 2010])}
    groups |= {f"Kerala average, {y}": (kerala, days[days.year == y]) for y in YEARS}
    groups |= {f"{name}, 2000-2009": (part.set_index("imd_label"), days[days.year < 2010])
               for name, part in k.groupby("district")}
    rows = {name: shift_correlations(t["imerg_mean_mm"], t["rain_mean_mm"], d) for name, (t, d) in groups.items()}
    table = pd.DataFrame(rows).T
    table["highest_shift"] = table[list(SHIFTS)].idxmax(axis=1)
    return table.rename_axis("series")


def process_year(year: int, cells: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """One year of data checks, and its daily district rows."""
    rain = to_imd_cells(xr.concat([load_month(year, m) for m in range(1, 13)], dim="time"))
    v = rain.values
    t, i, j = np.unravel_index(np.nanargmax(v), v.shape)
    same = np.nanmax(np.abs(np.diff(v, axis=0)), axis=(1, 2)) == 0
    check = {"year": year, "days": len(v), "days_with_missing_cells": int(np.isnan(v).any(axis=(1, 2)).sum()),
             "days_dry_everywhere": int((np.nanmax(v, axis=(1, 2)) == 0).sum()),
             "repeated_days": int(same.sum()), "max_mm": v[t, i, j],
             "imd_label": f"{pd.Timestamp(rain['time'].values[t]):%Y-%m-%d}",
             "lat": float(rain["lat"][i]), "lon": float(rain["lon"][j])}
    return check, district_daily(rain, cells)


def main() -> None:
    cells = cell_table(study_districts(gpd.read_file(BOUNDARY_FILE)), GRID_LATS, GRID_LONS)
    with ProcessPoolExecutor(WORKERS) as pool:  # reading the compressed months is the slow part
        checks, daily = zip(*pool.map(process_year, YEARS, repeat(cells)), strict=True)
    both = add_imerg(pd.read_parquet(DAILY_FILE), pd.concat(daily, ignore_index=True))
    both.to_parquet(BOTH_FILE, index=False)
    checks = pd.DataFrame(list(checks))
    checks.to_csv(CHECKS, index=False, float_format="%.2f")
    print(checks.to_string(index=False, float_format="%.2f"))
    print(f"\n{BOTH_FILE.name}: {len(both)} rows; missing IMERG district-days: {int(both['imerg_max_mm'].isna().sum())}")

    table = shift_table(both)
    table.to_csv(SHIFT_FILE, float_format="%.4f")
    print(f"\nShift test\n{table.round(3).to_string()}")
    if table.loc["Kerala average, 2000-2019", "highest_shift"] != 0:
        raise SystemExit("STOP: shift 0 does not win. Do not shift dates; find the reason first.")


if __name__ == "__main__":
    main()
