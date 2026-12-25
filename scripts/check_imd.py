"""Check the raw IMD files, then save the daily district table.

    python scripts/check_imd.py
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd

from kerala_rain.config import SEASON_MONTHS
from kerala_rain.districts import cell_table, study_districts
from kerala_rain.observations import (
    BOUNDARY_FILE,
    DAILY_FILE,
    GRID_LATS,
    GRID_LONS,
    ROOT,
    YEARS,
    district_daily,
    imd_path,
    load_year,
)

LARGE_MM = 500
LABEL_CHECKS = (("2018-08-14", "2018-08-18"), ("2019-08-07", "2019-08-10"))


def raw_codes(year: int) -> tuple[int, int]:
    """(-999 values, other negative or non-finite values), read without imdlib."""
    raw = np.fromfile(imd_path(year), dtype="<f4")
    missing = raw == -999
    return int(missing.sum()), int(((raw < 0) & ~missing).sum() + (~np.isfinite(raw)).sum())


def large_values(rain, study_cells: set) -> pd.DataFrame:
    """Cells above LARGE_MM, with the mean of their 8 neighbours as a plausibility clue."""
    v, rows = rain.values, []
    for t, i, j in np.argwhere(v > LARGE_MM):
        around = v[t, max(i - 1, 0):i + 2, max(j - 1, 0):j + 2]
        others = around[~np.isnan(around)]
        near = (others.sum() - v[t, i, j]) / (len(others) - 1) if len(others) > 1 else np.nan
        lat, lon = float(GRID_LATS[i]), float(GRID_LONS[j])
        rows.append((f"{pd.Timestamp(rain['time'].values[t]):%Y-%m-%d}", lat, lon, v[t, i, j], near, (lat, lon) in study_cells))
    return pd.DataFrame(rows, columns=["imd_label", "lat", "lon", "mm", "neighbour_mean_mm", "in_study_area"])


def dry_days(season: pd.DataFrame) -> pd.DatetimeIndex:
    """Days with zero rain in every district. A day with any missing district does not count."""
    highest = season.groupby("imd_label")["rain_max_mm"].max(skipna=False)
    return pd.DatetimeIndex(highest.index[highest == 0])


def main() -> None:
    cells = cell_table(study_districts(gpd.read_file(BOUNDARY_FILE)), GRID_LATS, GRID_LONS)
    study_cells = set(zip(cells["lat"], cells["lon"], strict=True))
    kerala = cells[cells["state"] == "Kerala"]
    print("Kerala cells per district:", kerala.groupby("district").size().to_dict())
    print(f"Kerala distinct cells: {len(kerala.drop_duplicates(['lat', 'lon']))}")

    daily, yearly, large = [], [], []
    for year in YEARS:
        rain = load_year(year)  # stops here on wrong dates, wrong grid or a surviving -999
        codes, bad = raw_codes(year)
        i, j = np.unravel_index(np.nanargmax(rain.values), rain.shape)[1:]
        t = int(np.nanargmax(rain.values[:, i, j]))
        india_max = np.nanmax(rain.values, axis=(1, 2))
        same_as_yesterday = np.nanmax(np.abs(np.diff(rain.values, axis=0)), axis=(1, 2)) == 0
        in_season = np.isin(rain["time"].dt.month.values, SEASON_MONTHS)
        yearly.append({
            "year": year, "days": rain.sizes["time"], "raw_minus_999": codes, "other_bad_values": bad,
            "nan_after_loading": int(np.isnan(rain.values).sum()), "repeated_wet_days": int((same_as_yesterday & (india_max[1:] > 0)).sum()),
            "all_india_dry_days": int((india_max == 0).sum()),
            "of_those_in_season": int(((india_max == 0) & in_season).sum()),
            "max_mm": rain.values[t, i, j], "imd_label": f"{pd.Timestamp(rain['time'].values[t]):%Y-%m-%d}",
            "lat": GRID_LATS[i], "lon": GRID_LONS[j],
        })
        large.append(large_values(rain, study_cells))
        daily.append(district_daily(rain, cells))

    table = pd.concat(daily, ignore_index=True)
    DAILY_FILE.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(DAILY_FILE, index=False)
    checks = pd.DataFrame(yearly)
    checks.to_csv(ROOT / "reports" / "imd_yearly_checks.csv", index=False, float_format="%.2f")
    over = pd.concat([x for x in large if len(x)], ignore_index=True)
    over.to_csv(ROOT / "reports" / "imd_over_500mm.csv", index=False, float_format="%.2f")

    print(f"\nDays in total: {checks['days'].sum()}; grid {len(GRID_LATS)} x {len(GRID_LONS)}")
    print(checks.to_string(index=False, float_format="%.2f"))
    print(f"\nValues above {LARGE_MM} mm: {len(over)}; in study cells: {int(over['in_study_area'].sum())}")
    print(over.to_string(index=False, float_format="%.2f"))

    print(f"\n{DAILY_FILE.name}: {len(table)} rows, {table.groupby(['state', 'district']).ngroups} districts")
    print("Missing cell-days per district:")
    print(table.groupby(["state", "district"])["cells_missing"].sum().to_string())
    season = table[(table["state"] == "Kerala") & table["imd_label"].dt.month.isin(SEASON_MONTHS)]
    dry = dry_days(season)
    print(f"June-September days with zero rain in every Kerala cell: {len(dry)}", list(dry.strftime("%Y-%m-%d")))
    for a, b in LABEL_CHECKS:
        days = season[season["imd_label"].between(a, b)]
        print(f"\nDistrict maximum, mm, by IMD label (24 hours ending 08:30 IST), {a} to {b}")
        print(days.pivot(index="district", columns="imd_label", values="rain_max_mm")
              .rename(columns=lambda d: f"{d:%d %b}").round(1).to_string())


if __name__ == "__main__":
    main()
