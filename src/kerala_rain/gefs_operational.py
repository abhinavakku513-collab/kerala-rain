"""Operational GEFSv12 forecasts for the extra test on June-September 2021-2025.

Same model as the reforecast, other files: one per forecast hour, holding every variable.
One saved file per start date holds the rain buckets and the three extra fields, under the names
that `gefs.daily_rain` and `extra_fields.district_features` already read.
docs/TEST_LOCK_2021_2025.md lists every difference from the reforecast.
Fetching, checking and resuming reuse `gefs.py`. No observed rain is read here.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .extra_fields import FIELDS, HOUR, decode_extra, find_message, in_range
from .gefs import (
    LATS,
    LONS,
    MATCH,
    WORKERS,
    buckets_for,
    date_path,
    decode,
    decode_field,
    download_each,
    expected_keys,
    get_bytes,
    load_date,
    new_session,
    problem_in,
    save,
)
from .gefs_index import MEMBERS, Message, parse_idx
from .observations import ROOT
from .windows import Bucket

BASE = "https://noaa-gefs-pds.s3.amazonaws.com"
OPERATIONAL_DIR = ROOT / "data" / "raw" / "gefs_operational"
OPERATIONAL_YEARS = tuple(range(2021, 2026))
LEADS = (2, 3)       # the frozen 2019 model uses the previous day's forecast too
WIND = "u850_ms"     # the only field without a 0.25 degree file
HALF = 0.5
HALF_GRID = {"Ni": 720, "Nj": 361, "longitudeOfLastGridPointInDegrees": 359.5}
# Start dates NOAA cannot supply in full. The whole date leaves every model. Each needs a row in docs/DECISIONS.md.
OPERATIONAL_GAPS: dict[date, str] = {}

Wanted = Bucket | str  # a rain bucket, or the name of an extra field


# ---- addresses and index files ----

def hour_url(init: date, member: str, hour: int, half_degree: bool = False) -> str:
    if member not in MEMBERS:
        raise ValueError(f"unexpected member {member}")
    name = f"ge{member}.t00z." + ("pgrb2a.0p50" if half_degree else "pgrb2s.0p25") + f".f{hour:03d}"
    return f"{BASE}/gefs.{init:%Y%m%d}/00/atmos/{'pgrb2ap5' if half_degree else 'pgrb2sp25'}/{name}"


def url_for(init: date, member: str, wanted: Wanted) -> str:
    """The rain bucket ending at hour h is in the file of hour h."""
    return hour_url(init, member, HOUR if isinstance(wanted, str) else wanted[1], wanted == WIND)


def find(text: str, wanted: Wanted) -> Message:
    """The one index line for this bucket or field. Refuses none, or more than one."""
    if isinstance(wanted, str):
        return find_message(text, wanted)
    found = [m for m in parse_idx(text) if m.bucket == wanted]
    if len(found) != 1:
        raise KeyError(f"index has {len(found)} lines for rain bucket {wanted}")
    return found[0]


# ---- decoding ----

def half_to_quarter(values: np.ndarray) -> np.ndarray:
    """Global 0.5 degree field, north to south, to our 0.25 degree box, south to north, by straight-line interpolation."""
    lats, lons = LATS[::2], LONS[::2]
    if np.abs(np.r_[lats[-1] - LATS[-1], lons[-1] - LONS[-1]]).max() > MATCH:
        raise ValueError("the box does not start and end on 0.5 degree points")
    rows, cols = np.rint((90 - lats) / HALF).astype(int), np.rint((lons % 360) / HALF).astype(int)
    if np.abs(90 - rows * HALF - lats).max() > MATCH or np.abs(cols * HALF - lons % 360).max() > MATCH:
        raise ValueError("the box is not on the 0.5 degree grid")
    coarse = values[np.ix_(rows, cols)]
    out = np.empty((len(LATS), len(LONS)))
    out[::2, ::2] = coarse
    out[1::2, ::2] = (coarse[:-1] + coarse[1:]) / 2
    out[:, 1::2] = (out[:, :-1:2] + out[:, 2::2]) / 2
    return out


def decode_wind(raw: bytes, init: date, member: str) -> np.ndarray:
    keys = FIELDS[WIND].keys | {"stepType": "instant"} | expected_keys(init, member, (HOUR, HOUR)) | HALF_GRID
    return in_range(decode_field(raw, keys, half_to_quarter)[0], WIND)


# ---- one start date ----

def fetch_operational(init: date) -> xr.Dataset:
    """Rain for leads 2 and 3 and the three extra fields, five members. Raises if anything is absent or wrong."""
    if init.year not in OPERATIONAL_YEARS:
        raise PermissionError("only 2021-2025 was approved")
    begun = time.perf_counter()
    buckets, names = buckets_for(LEADS), list(FIELDS)
    rain = np.full((len(MEMBERS), len(buckets), len(LATS), len(LONS)), np.nan, "f4")
    fields = {n: np.full((len(MEMBERS), len(LATS), len(LONS)), np.nan, "f4") for n in names}
    size, step = np.zeros((len(MEMBERS), len(buckets)), "i4"), np.zeros((len(MEMBERS), len(buckets)))
    field_size, index_size = np.zeros((len(names), len(MEMBERS)), "i4"), np.zeros(len(MEMBERS), "i4")
    jobs_wanted = [(i, w) for i in range(len(MEMBERS)) for w in (*buckets, *names)]
    with new_session() as session, ThreadPoolExecutor(WORKERS) as pool:
        urls = sorted({(i, url_for(init, MEMBERS[i], w)) for i, w in jobs_wanted})  # moisture and CAPE share a file
        texts = dict(zip(urls, pool.map(lambda u: get_bytes(session, u[1] + ".idx"), urls), strict=True))
        for (i, _), text in texts.items():
            index_size[i] += len(text)
        jobs = {}
        try:
            for i, w in jobs_wanted:
                url = url_for(init, MEMBERS[i], w)
                jobs[pool.submit(get_bytes, session, url, find(texts[i, url].decode("ascii"), w))] = i, w
            for job in as_completed(jobs):  # threads fetch, this one thread decodes
                (i, w), raw = jobs[job], job.result()
                if isinstance(w, str):
                    fields[w][i] = decode_wind(raw, init, MEMBERS[i]) if w == WIND else decode_extra(raw, init, MEMBERS[i], w)
                    field_size[names.index(w), i] = len(raw)
                else:
                    j = buckets.index(w)
                    rain[i, j], step[i, j] = decode(raw, init, MEMBERS[i], w)
                    size[i, j] = len(raw)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    where = ("member", "bucket")
    return xr.Dataset(
        {"rain_mm": ((*where, "lat", "lon"), rain), "message_bytes": (where, size), "step_mm": (where, step),
         "field_bytes": (("field", "member"), field_size), "index_bytes": ("member", index_size)}
        | {n: (("member", "lat", "lon"), v) for n, v in fields.items()},
        coords={"member": list(MEMBERS), "lat": LATS, "lon": LONS,
                "start_hour": ("bucket", [b[0] for b in buckets]), "end_hour": ("bucket", [b[1] for b in buckets])},
        attrs={"init_date": f"{init:%Y-%m-%d}", "forecast_hour": HOUR, "source": "NOAA GEFSv12 operational, 00 UTC",
               "wind_grid": "0.5 degree, interpolated to 0.25", "seconds": time.perf_counter() - begun})


# ---- files ----

def load_operational(init: date, folder: Path = OPERATIONAL_DIR) -> xr.Dataset:
    """One saved start date, checked. Reading the values also tests their checksums."""
    data = load_date(init, LEADS, folder)
    if data.attrs.get("source") != "NOAA GEFSv12 operational, 00 UTC" or data.attrs.get("forecast_hour") != HOUR:
        raise ValueError("the file is not an operational forecast at the right hour")
    for name in FIELDS:
        if not np.isfinite(data[name].values).all():
            raise ValueError(f"{name} is missing")
        in_range(data[name].values, name)
    return data


def problem_with_operational(init: date, folder: Path = OPERATIONAL_DIR) -> str | None:
    """None if the saved file is good, otherwise why not."""
    return problem_in(date_path(init, folder), lambda: load_operational(init, folder))


def download_operational(inits: Iterable[date], folder: Path = OPERATIONAL_DIR,
                         fetch: Callable[[date], xr.Dataset] = fetch_operational) -> pd.DataFrame:
    """Resumable: good files are kept, unfinished or damaged ones are fetched. One log row per date."""
    return download_each(inits, lambda i: date_path(i, folder), lambda i: load_operational(i, folder), fetch,
                         lambda data, path: save(data, path, ("rain_mm", *FIELDS)), OPERATIONAL_GAPS)
