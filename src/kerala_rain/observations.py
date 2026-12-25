"""Read IMD gridded rain and turn it into daily district values.

The date on every value is the IMD label: the END of the 24 hours, 08:30 IST.
"""
from __future__ import annotations

import calendar
from collections.abc import Iterable
from pathlib import Path

import imdlib
import numpy as np
import pandas as pd
import xarray as xr

from .splits import DEV_YEARS, TEST_YEARS

ROOT = Path(__file__).resolve().parents[2]
IMD_DIR = ROOT / "data" / "raw" / "imd"
BOUNDARY_FILE = ROOT / "data" / "raw" / "boundaries" / "2011_Dist.shp"
DAILY_FILE = ROOT / "data" / "interim" / "district_daily_imd.parquet"

YEARS = DEV_YEARS + TEST_YEARS
GRID_LATS = 6.5 + 0.25 * np.arange(129)
GRID_LONS = 66.5 + 0.25 * np.arange(135)


def imd_path(year: int, folder: Path = IMD_DIR) -> Path:
    return folder / f"Rainfall_ind{year}_rfp25.grd"


def expected_bytes(year: int) -> int:
    """Exact file size: one 4-byte number per cell per day."""
    return (365 + calendar.isleap(year)) * len(GRID_LATS) * len(GRID_LONS) * 4


def check_rain(rain: xr.DataArray, year: int) -> None:
    """Refuse a year with wrong dates, a wrong grid or leftover missing codes."""
    wanted = pd.date_range(f"{year}-01-01", f"{year}-12-31")
    if not pd.DatetimeIndex(rain["time"].values).equals(wanted):
        raise ValueError(f"{year}: dates are missing, repeated or out of order")
    for name, grid in (("lat", GRID_LATS), ("lon", GRID_LONS)):
        if rain.sizes[name] != len(grid) or not np.allclose(rain[name], grid):
            raise ValueError(f"{year}: unexpected {name} grid")
    if (rain.values < 0).any():
        raise ValueError(f"{year}: negative rain, so a missing code such as -999 survived")


def load_year(year: int, folder: Path = IMD_DIR) -> xr.DataArray:
    """One checked year of rain in mm (time, lat, lon). Missing is NaN, never zero."""
    path = imd_path(year, folder)
    if not path.is_file() or path.stat().st_size != expected_bytes(year):
        raise FileNotFoundError(f"{path} is absent or incomplete: run scripts/get_imd.py")
    rain = imdlib.open_data("rain", year, year, file_dir=str(folder)).get_xarray()["rain"]
    rain = rain.transpose("time", "lat", "lon")
    check_rain(rain, year)
    return rain


def district_daily(rain: xr.DataArray, cells: pd.DataFrame) -> pd.DataFrame:
    """One row per district per day: highest and mean rain over the district's cells.

    `cells` comes from `districts.cell_table`. If any cell is missing that day, both
    values are NaN: the missing cell could hold the maximum. The mean gives every
    cell the same weight.
    """
    if (rain.values < 0).any():
        raise ValueError("negative rain: convert missing codes to NaN first")
    parts = []
    for (state, district), group in cells.groupby(["state", "district"], sort=True):
        points = {k: xr.DataArray(group[k].to_numpy(), dims="cell") for k in ("lat", "lon")}
        values = rain.sel(points, method="nearest", tolerance=0.01).transpose("time", "cell").values
        parts.append(pd.DataFrame({
            "state": state,
            "district": district,
            "imd_label": pd.DatetimeIndex(rain["time"].values),
            "rain_max_mm": values.max(axis=1),    # NaN if any cell is NaN
            "rain_mean_mm": values.mean(axis=1),
            "cells": len(group),
            "cells_missing": np.isnan(values).sum(axis=1),
        }))
    return pd.concat(parts, ignore_index=True)


def build_daily_table(cells: pd.DataFrame, years: Iterable[int] = YEARS, folder: Path = IMD_DIR) -> pd.DataFrame:
    return pd.concat([district_daily(load_year(y, folder), cells) for y in years], ignore_index=True)
