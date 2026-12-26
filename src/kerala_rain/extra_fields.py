"""The planned extra comparison: moisture, instability and wind at one forecast hour.

Hour 39 is the middle of the lead 2 window (hours 27-51). These are forecast inputs only: no
observed rain and no model result.
Fetching, checking and resuming reuse `gefs.py`.
"""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
import xarray as xr

from .gefs import (
    LATS,
    LONS,
    WORKERS,
    BadDownload,
    decode_field,
    download_each,
    expected_keys,
    get_bytes,
    new_session,
    save,
)
from .gefs_index import MEMBERS, Message, apcp_url
from .model_table import district_masks
from .observations import ROOT
from .splits import DEV_YEARS, TEST_YEARS

EXTRA_DIR = ROOT / "data" / "raw" / "gefs_extra"
HOUR = 39
# Start dates NOAA cannot supply in full. The whole date leaves both models of the comparison. Each needs a row in docs/DECISIONS.md.
EXTRA_GAPS = {
    date(2004, 9, 26): "NOAA has no 1-10 day CAPE file for member p03, only its index (checked 2026-12-26)",
}


@dataclass(frozen=True)
class Field:
    file: str                      # name in the archive
    index: str                     # variable and level in the index file
    keys: dict[str, object]        # what the message must say
    low: float                     # values outside low to high are refused as a decoding fault
    high: float


FIELDS = {
    "pwat_mm": Field("pwat_eatm", "PWAT:entire atmosphere (considered as a single layer)",
                     {"shortName": "pwat", "units": "kg m**-2", "typeOfLevel": "atmosphereSingleLayer"}, 0, 120),
    "cape_jkg": Field("cape_sfc", "CAPE:surface", {"shortName": "cape", "units": "J kg**-1", "typeOfLevel": "surface"}, 0, 12000),
    "u850_ms": Field("ugrd_pres", "UGRD:850 mb", {"shortName": "u", "units": "m s**-1", "typeOfLevel": "isobaricInhPa", "level": 850}, -120, 120),
}
EXTRA_FEATURES = tuple(f"fc2_{name}" for name in FIELDS)


def field_url(init: date, member: str, name: str) -> str:
    return apcp_url(init, member).replace("apcp_sfc", FIELDS[name].file)


def find_message(text: str, name: str) -> Message:
    """The one index line for this field at hour 39. Refuses none, or more than one."""
    rows = [line.split(":") for line in text.strip().splitlines()]
    at = [i for i, r in enumerate(rows) if ":".join(r[3:5]) == FIELDS[name].index and re.fullmatch(rf"{HOUR} hour fcst", r[5])]
    if len(at) != 1:
        raise KeyError(f"index has {len(at)} lines for {name} at hour {HOUR}")
    end = int(rows[at[0] + 1][1]) - 1 if at[0] + 1 < len(rows) else None
    return Message((HOUR, HOUR), int(rows[at[0]][1]), end)


def decode_extra(raw: bytes, init: date, member: str, name: str) -> np.ndarray:
    """Field values on our box. Call from one thread at a time, as for rain."""
    values, _ = decode_field(raw, FIELDS[name].keys | {"stepType": "instant"} | expected_keys(init, member, (HOUR, HOUR)))
    return in_range(values, name)


def in_range(values: np.ndarray, name: str) -> np.ndarray:
    """The same values, or an error if they look like a decoding fault."""
    field = FIELDS[name]
    if values.min() < field.low or values.max() > field.high:
        raise BadDownload(f"{name} runs from {values.min()} to {values.max()}, outside {field.low} to {field.high}")
    return values


def fetch_extra(init: date) -> xr.Dataset:
    """Three fields, five members, one start date. Raises if anything is absent or wrong."""
    if init.year not in DEV_YEARS + TEST_YEARS:
        raise PermissionError("only 2000-2019 was approved")
    begun = time.perf_counter()
    values = {n: np.full((len(MEMBERS), len(LATS), len(LONS)), np.nan, "f4") for n in FIELDS}
    size, index = np.zeros((len(FIELDS), len(MEMBERS)), "i4"), np.zeros((len(FIELDS), len(MEMBERS)), "i4")
    with new_session() as session, ThreadPoolExecutor(WORKERS) as pool:

        def one(name: str, member: str) -> tuple[bytes, int]:
            url = field_url(init, member, name)
            text = get_bytes(session, url + ".idx")
            return get_bytes(session, url, find_message(text.decode("ascii"), name)), len(text)

        jobs = {pool.submit(one, n, m): (i, n, j, m) for i, n in enumerate(FIELDS) for j, m in enumerate(MEMBERS)}
        try:
            for job in as_completed(jobs):  # threads fetch, this one thread decodes
                i, name, j, member = jobs[job]
                raw, index[i, j] = job.result()
                values[name][j] = decode_extra(raw, init, member, name)
                size[i, j] = len(raw)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    return xr.Dataset({n: (("member", "lat", "lon"), v) for n, v in values.items()}
                      | {"message_bytes": (("field", "member"), size), "index_bytes": (("field", "member"), index)},
                      coords={"member": list(MEMBERS), "lat": LATS, "lon": LONS},
                      attrs={"init_date": f"{init:%Y-%m-%d}", "forecast_hour": HOUR, "source": "NOAA GEFSv12 reforecast",
                             "seconds": time.perf_counter() - begun})


# ---- files ----

def extra_path(init: date, folder: Path = EXTRA_DIR) -> Path:
    return folder / f"gefs_extra_{init:%Y%m%d}.nc"


def load_extra(init: date, folder: Path = EXTRA_DIR) -> xr.Dataset:
    """One saved start date, checked. Reading the values also tests their checksums."""
    with netCDF4.Dataset(extra_path(init, folder)) as f:
        f.set_auto_mask(False)
        parts = {k: (v.dimensions, np.asarray(v[:])) for k, v in f.variables.items()}
        attrs = {k: f.getncattr(k) for k in f.ncattrs()}
    axes = ("member", "lat", "lon")
    data = xr.Dataset({k: v for k, v in parts.items() if k not in axes}, coords={k: parts[k] for k in axes}, attrs=attrs)
    if data.attrs["init_date"] != f"{init:%Y-%m-%d}" or data.attrs["forecast_hour"] != HOUR:
        raise ValueError("the file holds a different start date or hour")
    if data["member"].values.tolist() != list(MEMBERS) or not (np.array_equal(data["lat"], LATS) and np.array_equal(data["lon"], LONS)):
        raise ValueError("unexpected members or grid")
    for name, field in FIELDS.items():
        if not np.isfinite(v := data[name].values).all() or v.min() < field.low or v.max() > field.high:
            raise ValueError(f"{name} is missing or out of range")
    return data


def download_extra(inits, folder: Path = EXTRA_DIR, fetch=fetch_extra) -> pd.DataFrame:
    """Resumable: good files are kept, unfinished or damaged ones are fetched. One log row per date."""
    return download_each(inits, lambda i: extra_path(i, folder), lambda i: load_extra(i, folder), fetch,
                         lambda data, path: save(data, path, tuple(FIELDS)), EXTRA_GAPS)


# ---- features ----

def join_features(table: pd.DataFrame, features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(rows with the new features, dropped rows). Only recorded source gaps may be dropped; nothing is filled."""
    joined = table.merge(features, on=["init_date", "state", "district"], how="left", validate="one_to_one")
    gone = joined[list(EXTRA_FEATURES)].isna().any(axis=1)
    unknown = set(joined.loc[gone, "init_date"].dt.date) - set(EXTRA_GAPS)
    if unknown:
        raise ValueError(f"no new features for start dates that are not recorded gaps: {sorted(unknown)}")
    return joined[~gone].reset_index(drop=True), joined[gone].reset_index(drop=True)


def district_features(data: xr.Dataset, cells: pd.DataFrame) -> pd.DataFrame:
    """Average over the district's cells, then over the five members. One row per district."""
    rows = []
    for (state, district), group in cells.groupby(["state", "district"]):
        inside = district_masks(group, data["lat"].values, data["lon"].values)["inside"]
        rows.append({"init_date": pd.Timestamp(data.attrs["init_date"]), "state": state, "district": district}
                    | {f"fc2_{n}": float(data[n].values[:, inside].astype("f8").mean(axis=1).mean()) for n in FIELDS})
    return pd.DataFrame(rows)
