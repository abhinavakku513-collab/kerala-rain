"""Download IMERG V07 Final rain, summed to IMD days on Earth Engine, into data/raw/imerg.

One small file a month, on IMERG's own 0.1 degree pixels. Safe to rerun: good files
are kept. Sign in first with `earthengine authenticate` and `earthengine set_project`.

    python scripts/get_imerg.py --trial     10 days only: shows size and time
    python scripts/get_imerg.py --season    June to September, 2000-2019
    python scripts/get_imerg.py             every month, 2000-2019
"""
from __future__ import annotations

import argparse
import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import ee
import numpy as np
import pandas as pd
import requests
import xarray as xr

from kerala_rain.config import SEASON_MONTHS
from kerala_rain.imerg import (
    FINE,
    FINE_LATS,
    FINE_LONS,
    IMERG_DIR,
    NORTH,
    WEST,
    complete_labels,
    daily_rain,
    image_times,
    month_path,
)
from kerala_rain.observations import YEARS

COLLECTION, BAND = "NASA/GPM_L3/IMERG_V07", "precipitation"
ENDPOINT = "https://earthengine-highvolume.googleapis.com"
ATTEMPTS, WORKERS = 3, 8
TRIAL_LABELS = [d.date() for d in pd.date_range("2005-07-20", periods=10)]
SHAPE = (len(FINE_LATS), len(FINE_LONS))


def month_labels(year: int, month: int) -> list[date]:
    start = pd.Timestamp(year, month, 1)
    return [d.date() for d in pd.date_range(start, start + pd.offsets.MonthEnd(0))]


def final_images() -> ee.ImageCollection:
    """'permanent' means the Final run. Late-run images are marked 'provisional'."""
    return ee.ImageCollection(COLLECTION).filter(ee.Filter.eq("status", "permanent")).select(BAND)


def day_bands(images: ee.ImageCollection, label: date) -> ee.Image:
    """Two bands for one label: the sum of the 48 rates, and how many were valid."""
    times = image_times(label)
    day = images.filterDate(times[0], times[-1] + 1)  # the end is excluded
    name = f"{label:%Y%m%d}"
    return ee.Image.cat(day.sum().unmask(0).toFloat().rename(f"sum_{name}"),
                        day.count().unmask(0).toUint16().rename(f"n_{name}"))


def fetch(labels: list[date]) -> tuple[xr.Dataset, int]:
    """Daily rain for `labels`, and the bytes received. Incomplete days are NaN."""
    images = final_images()
    span = images.filterDate(image_times(labels[0])[0], image_times(labels[-1])[-1] + 1)
    usable = complete_labels(labels, span.aggregate_array("system:time_start").getInfo())
    total = np.zeros((len(labels), *SHAPE), "f4")
    count = np.zeros((len(labels), *SHAPE), "u2")
    received = 0
    if usable:
        raw = ee.data.computePixels({
            "expression": ee.Image.cat([day_bands(images, d) for d in usable]),
            "fileFormat": "NPY",
            "grid": {
                "dimensions": {"width": SHAPE[1], "height": SHAPE[0]},
                "affineTransform": {"scaleX": FINE, "shearX": 0, "translateX": WEST,
                                    "shearY": 0, "scaleY": -FINE, "translateY": NORTH},
                "crsCode": "EPSG:4326",
            },
        })
        received = len(raw)
        pixels = np.load(io.BytesIO(raw), allow_pickle=False)
        if pixels.shape != SHAPE:
            raise ValueError(f"expected {SHAPE} pixels, got {pixels.shape}")
        for d in usable:  # Earth Engine sends north first; we store south first, like IMD
            k = labels.index(d)
            total[k] = pixels[f"sum_{d:%Y%m%d}"][::-1]
            count[k] = pixels[f"n_{d:%Y%m%d}"][::-1]
    dims = ("time", "lat", "lon")
    data = xr.Dataset({"rain_mm": (dims, daily_rain(total, count).astype("f4")), "half_hours": (dims, count)},
                      coords={"time": pd.DatetimeIndex(labels), "lat": FINE_LATS, "lon": FINE_LONS})
    data.attrs = {"source": COLLECTION, "band": BAND, "time_meaning": "IMD label: END of 24 h, 03 UTC"}
    return data, received


def save(data: xr.Dataset, path: Path) -> None:
    """Write beside the target, then rename, so a half-written file never looks finished."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    data.to_netcdf(part, encoding={k: {"zlib": True, "complevel": 4} for k in data.data_vars})
    part.replace(path)


def is_complete(path: Path, labels: list[date]) -> bool:
    """The file opens, holds exactly these labels, and has both variables on our grid."""
    if not path.is_file():
        return False
    try:
        with xr.open_dataset(path) as data:
            data.load()
            return (pd.DatetimeIndex(data["time"].values).equals(pd.DatetimeIndex(labels))
                    and data["rain_mm"].shape == data["half_hours"].shape == (len(labels), *SHAPE))
    except (OSError, ValueError, KeyError, RuntimeError):
        return False  # damaged: the caller fetches it again


def fetch_month(year: int, month: int, folder: Path = IMERG_DIR) -> str:
    """Return 'kept' or 'downloaded'. Raises if the month cannot be fetched."""
    path, labels = month_path(year, month, folder), month_labels(year, month)
    if is_complete(path, labels):
        return "kept"
    for attempt in range(1, ATTEMPTS + 1):
        try:
            save(fetch(labels)[0], path)
            return "downloaded"
        except (ee.EEException, requests.RequestException, TimeoutError, ConnectionError) as err:
            if attempt == ATTEMPTS:
                raise
            print(f"{year}-{month:02d}: attempt {attempt} failed ({err}); retrying", flush=True)
            time.sleep(5 * attempt)
    raise AssertionError("unreachable")


def trial() -> None:
    start = time.perf_counter()
    data, received = fetch(TRIAL_LABELS)
    seconds = time.perf_counter() - start
    path = IMERG_DIR / "trial.nc"
    save(data, path)
    n = len(TRIAL_LABELS)
    print(f"{n} labels, {TRIAL_LABELS[0]} to {TRIAL_LABELS[-1]}, saved to {path.name}")
    print(f"{seconds:.1f} s; {received:,} bytes received; {path.stat().st_size:,} bytes on disk")
    print(f"half-hours per pixel-day: {int(data['half_hours'].min())} to {int(data['half_hours'].max())}; "
          f"missing pixel-days: {int(data['rain_mm'].isnull().sum())}")
    for name, months in (("June-September", SEASON_MONTHS), ("every month", range(1, 13))):
        days = sum(len(month_labels(y, m)) for y in YEARS for m in months)
        k = days / n
        print(f"{name}: {days} days, about {received * k / 1e6:.0f} MB received, "
              f"{path.stat().st_size * k / 1e6:.0f} MB on disk, {seconds * k / 60:.0f} min one at a time")


def download(months: list[tuple[int, int]]) -> int:
    failed = []

    def one(ym: tuple[int, int]) -> str:
        try:
            return fetch_month(*ym)
        except (ee.EEException, requests.RequestException, TimeoutError, ConnectionError, ValueError) as err:
            failed.append(ym)
            return f"FAILED: {err}"

    with ThreadPoolExecutor(WORKERS) as pool:
        for (y, m), result in zip(months, pool.map(one, months), strict=True):
            print(f"{y}-{m:02d}: {result}", flush=True)
    print(f"{len(months) - len(failed)} of {len(months)} months complete; failed: {sorted(failed) or 'none'}")
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--trial", action="store_true")
    choice.add_argument("--season", action="store_true")
    args = parser.parse_args()
    ee.Initialize(opt_url=ENDPOINT)
    if args.trial:
        trial()
        return 0
    return download([(y, m) for y in YEARS for m in (SEASON_MONTHS if args.season else range(1, 13))])


if __name__ == "__main__":
    sys.exit(main())
