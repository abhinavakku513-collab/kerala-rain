"""Turn IMERG half-hour rates into rain on IMD's days and IMD's 0.25 degree cells.

The date on every value is the IMD label: the END of the 24 hours, 08:30 IST.
"""
from __future__ import annotations

from collections.abc import Iterable
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .config import BOX
from .observations import GRID_LATS, GRID_LONS, ROOT
from .windows import imerg_window

IMERG_DIR = ROOT / "data" / "raw" / "imerg"
BOTH_FILE = ROOT / "data" / "interim" / "district_daily_both.parquet"
HALF_HOURS = 48
HOURS_PER_IMAGE = 0.5  # rates are mm per hour, so each image adds half its rate
FINE, COARSE = 0.1, 0.25

SOUTH, NORTH, WEST, EAST = BOX
FINE_LATS = np.round(np.arange(SOUTH + FINE / 2, NORTH, FINE), 2)
FINE_LONS = np.round(np.arange(WEST + FINE / 2, EAST, FINE), 2)


def month_path(year: int, month: int, folder: Path = IMERG_DIR) -> Path:
    return folder / f"imerg_{year}_{month:02d}.nc"


def image_times(label: date) -> list[int]:
    """Start times (UTC, milliseconds) of the 48 images that make up one IMD label."""
    start, _ = imerg_window(label)
    return [round((start + timedelta(minutes=30 * k)).timestamp() * 1000) for k in range(HALF_HOURS)]


def complete_labels(labels: Iterable[date], found_times: Iterable[int]) -> list[date]:
    """Labels whose 48 images each exist exactly once. The others must become missing."""
    count = pd.Series(list(found_times), dtype="int64").value_counts()
    return [d for d in labels if all(count.get(t, 0) == 1 for t in image_times(d))]


def daily_rain(rate_sum: np.ndarray, half_hours: np.ndarray) -> np.ndarray:
    """mm per day. A pixel without all 48 half-hours is NaN, never zero or a part total."""
    total, n = np.asarray(rate_sum, float), np.asarray(half_hours)
    if (n > HALF_HOURS).any():
        raise ValueError("more than 48 half-hours in a day: images are repeated")
    full = n == HALF_HOURS
    if not np.isfinite(total[full]).all() or (total[full] < 0).any():
        raise ValueError("negative or non-finite rain: a missing code survived")
    return np.where(full, total * HOURS_PER_IMAGE, np.nan)


def overlap_weights(fine: np.ndarray, coarse: np.ndarray) -> np.ndarray:
    """Share of each coarse cell (row) covered by each fine pixel (column), along one axis."""
    low = np.maximum(coarse[:, None] - COARSE / 2, fine[None, :] - FINE / 2)
    high = np.minimum(coarse[:, None] + COARSE / 2, fine[None, :] + FINE / 2)
    share = np.clip(high - low, 0, None) / COARSE
    share[share < 1e-9] = 0  # rounding where edges only touch
    if not np.allclose(share.sum(axis=1), 1):
        raise ValueError("a 0.25 degree cell is not fully covered by IMERG pixels")
    return share


def to_imd_cells(rain: xr.DataArray) -> xr.DataArray:
    """Average 0.1 degree rain to IMD's cells, weighting each pixel by its overlap.

    IMERG pixels straddle the IMD cell edges, so some pixels count in part. If any
    contributing pixel is missing, the cell is missing.
    """
    rain = rain.transpose("time", "lat", "lon")
    inside = [g[(g - COARSE / 2 >= lo) & (g + COARSE / 2 <= hi)]
              for g, lo, hi in ((GRID_LATS, SOUTH, NORTH), (GRID_LONS, WEST, EAST))]
    wy, wx = (overlap_weights(rain[k].values, g) for k, g in zip(("lat", "lon"), inside, strict=True))
    gone = np.isnan(rain.values)
    mean = wy @ np.where(gone, 0, rain.values) @ wx.T
    touched = wy @ gone.astype(float) @ wx.T > 0
    return xr.DataArray(np.where(touched, np.nan, mean), dims=("time", "lat", "lon"),
                        coords={"time": rain["time"].values, "lat": inside[0], "lon": inside[1]})


def load_month(year: int, month: int, folder: Path = IMERG_DIR) -> xr.DataArray:
    """One month of checked 0.1 degree rain (time, lat, lon) in mm. Missing is NaN."""
    path = month_path(year, month, folder)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is absent: run scripts/get_imerg.py")
    with xr.open_dataset(path) as data:
        data.load()
    start = pd.Timestamp(year, month, 1)
    if not pd.DatetimeIndex(data["time"].values).equals(pd.date_range(start, start + pd.offsets.MonthEnd(0))):
        raise ValueError(f"{path.name}: dates are missing, repeated or out of order")
    if (data["rain_mm"].notnull() & (data["half_hours"] != HALF_HOURS)).any():
        raise ValueError(f"{path.name}: a pixel with fewer than 48 half-hours has a value")
    return data["rain_mm"]


def add_imerg(imd_daily: pd.DataFrame, imerg_daily: pd.DataFrame) -> pd.DataFrame:
    """Put IMERG beside IMD. Both must hold the same districts, days and cell counts."""
    keys = ["state", "district", "imd_label"]
    names = {"rain_max_mm": "imerg_max_mm", "rain_mean_mm": "imerg_mean_mm",
             "cells_missing": "imerg_cells_missing", "cells": "imerg_cells"}
    both = imd_daily.merge(imerg_daily.rename(columns=names), on=keys, how="outer", validate="one_to_one",
                           indicator=True)
    if (both["_merge"] != "both").any():
        raise ValueError(f"{(both['_merge'] != 'both').sum()} district-days are in only one record")
    if (both["cells"] != both["imerg_cells"]).any():
        raise ValueError("the two records use different cells")
    return both.drop(columns=["_merge", "imerg_cells"])
