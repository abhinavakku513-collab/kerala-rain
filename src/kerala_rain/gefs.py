"""Download, check, crop and save the few GEFS rain messages we need.

One small file per forecast start date. It keeps the raw 3-hour and 6-hour buckets,
not only the 24-hour total, so every sum can be checked again later.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path

import eccodes as ec
import netCDF4
import numpy as np
import pandas as pd
import requests
import xarray as xr
from requests.adapters import HTTPAdapter

from .config import BOX, SEASON_MONTHS
from .gefs_index import MEMBERS, Message, apcp_url, parse_idx, select
from .observations import GRID_LATS, GRID_LONS, ROOT
from .windows import (
    Bucket,
    accumulate,
    lagged_sources,
    needed_buckets,
    target_label,
    window_hours,
)

GEFS_DIR = ROOT / "data" / "raw" / "gefs"
WORKERS = 8                  # most requests at once
RETRY_WAITS = (2, 4, 8, 16)  # seconds; 4 retries at most
TIMEOUT = 60
STEP = 0.25                  # GEFS grid spacing, degrees
MATCH = 1e-6                 # grid points must agree with IMD's this closely

# Start dates NOAA cannot supply in full. The whole date is skipped: SPEC section 3 uses 5 members.
# Each entry needs a row in docs/DECISIONS.md. Delete the entry to try the download again.
KNOWN_GAPS = {
    date(2006, 9, 15): "NOAA has no 1-10 day rain file for member p01, only its index (checked 2026-12-26)",
}

SOUTH, NORTH, WEST, EAST = BOX
LATS = GRID_LATS[(GRID_LATS >= SOUTH) & (GRID_LATS <= NORTH)]
LONS = GRID_LONS[(GRID_LONS >= WEST) & (GRID_LONS <= EAST)]


class MissingFile(Exception):
    """The archive does not have this file. Retrying will not help."""


class BadDownload(Exception):
    """The reply is not what we asked for."""


# ---- fetching ----

def new_session() -> requests.Session:
    session = requests.Session()
    session.mount("https://", HTTPAdapter(pool_maxsize=WORKERS))
    return session


def _get_once(session, url: str, message: Message | None) -> bytes:
    headers = message.header if message else {}
    with session.get(url, headers=headers, timeout=TIMEOUT, stream=True) as reply:  # stream: status before body
        if reply.status_code == 404:
            raise MissingFile(url)
        if reply.status_code == 429 or reply.status_code >= 500:
            raise requests.ConnectionError(f"HTTP {reply.status_code}")
        wanted = 206 if message else 200
        if reply.status_code != wanted:  # 200 to a range request means the whole file is coming
            raise BadDownload(f"HTTP {reply.status_code} instead of {wanted}")
        body = reply.content
        promised = int(reply.headers["Content-Length"])
    if len(body) != promised:
        raise requests.ConnectionError(f"got {len(body)} of {promised} bytes")
    if message and message.end is not None and len(body) != message.end - message.start + 1:
        raise BadDownload(f"range {message.header['Range']} returned {len(body)} bytes")
    return body


def get_bytes(session, url: str, message: Message | None = None) -> bytes:
    """A small whole file, or one byte range. Only connection problems are retried."""
    for wait in (*RETRY_WAITS, None):
        try:
            return _get_once(session, url, message)
        except requests.RequestException:
            if wait is None:
                raise
            time.sleep(wait)
    raise AssertionError("unreachable")


# ---- decoding ----

def expected_keys(init: date, member: str, bucket: Bucket) -> dict[str, object]:
    """What any message for this start, member and hours must say about itself, whatever the field."""
    return {
        "dataDate": int(f"{init:%Y%m%d}"), "dataTime": 0, "number": int(member[1:]),
        "stepUnits": 1, "startStep": bucket[0], "endStep": bucket[1],
        "gridType": "regular_ll", "Ni": 1440, "Nj": 721,
        "latitudeOfFirstGridPointInDegrees": 90.0, "latitudeOfLastGridPointInDegrees": -90.0,
        "longitudeOfFirstGridPointInDegrees": 0.0, "longitudeOfLastGridPointInDegrees": 359.75,
        "iScansNegatively": 0, "jScansPositively": 0, "jPointsAreConsecutive": 0,
        "numberOfMissing": 0,
    }


def crop(values: np.ndarray) -> np.ndarray:
    """Global field, north to south, to our box, south to north. Points must match IMD's."""
    rows, cols = np.rint((90 - LATS) / STEP).astype(int), np.rint((LONS % 360) / STEP).astype(int)
    if np.abs(90 - rows * STEP - LATS).max() > MATCH or np.abs(cols * STEP - LONS % 360).max() > MATCH:
        raise ValueError("GEFS and IMD grid points do not match")
    return values[np.ix_(rows, cols)]


RAIN_KEYS = {"shortName": "tp", "units": "kg m**-2", "stepType": "accum", "typeOfLevel": "surface"}


def decode(raw: bytes, init: date, member: str, bucket: Bucket) -> tuple[np.ndarray, float]:
    """(rain in mm on our box, storage step in mm)."""
    rain, step = decode_field(raw, RAIN_KEYS | expected_keys(init, member, bucket))
    if rain.min() < 0:
        raise BadDownload("negative rain")
    return rain, step


def decode_field(raw: bytes, expected: dict[str, object], to_box: Callable[[np.ndarray], np.ndarray] = crop) -> tuple[np.ndarray, float]:
    """(values on our box, storage step). Refuses a message we did not ask for.

    `to_box` turns the global grid named in `expected` (Nj rows, Ni columns) into our box.

    Call from one thread at a time: ecCodes crashed here when two threads decoded together.
    """
    if raw[:4] != b"GRIB" or raw[-4:] != b"7777":
        raise BadDownload("not one complete GRIB message")
    handle = ec.codes_new_from_message(raw)
    try:
        for key, want in expected.items():
            got = ec.codes_get(handle, key)
            if got != want:
                raise BadDownload(f"{key} is {got}, expected {want}")
        step = 2.0 ** ec.codes_get(handle, "binaryScaleFactor") / 10.0 ** ec.codes_get(handle, "decimalScaleFactor")
        values = to_box(ec.codes_get_values(handle).reshape(expected["Nj"], expected["Ni"]))
    finally:
        ec.codes_release(handle)
    if not np.isfinite(values).all():
        raise BadDownload("a value is missing or not finite")
    return values, step


# ---- one start date ----

def buckets_for(leads: Iterable[int]) -> list[Bucket]:
    """Every bucket needed for these leads, once each. Neighbouring leads share some."""
    return sorted(set().union(*(needed_buckets(lead) for lead in leads)))


def plan(session, init: date, member: str, leads: Iterable[int]) -> tuple[dict[Bucket, Message], int]:
    """Byte ranges to request for one member, and the size of its index file."""
    text = get_bytes(session, apcp_url(init, member) + ".idx")
    messages = parse_idx(text.decode("ascii"))
    return {m.bucket: m for lead in leads for m in select(messages, lead)}, len(text)


def fetch_date(init: date, leads: tuple[int, ...]) -> xr.Dataset:
    """All five members of one start date. Raises if anything is absent or wrong."""
    begun = time.perf_counter()
    buckets = buckets_for(leads)
    shape = (len(MEMBERS), len(buckets))
    rain = np.full((*shape, len(LATS), len(LONS)), np.nan, "f4")
    size, step = np.zeros(shape, "i4"), np.zeros(shape, "f8")
    with new_session() as session, ThreadPoolExecutor(WORKERS) as pool:
        plans = list(pool.map(lambda m: plan(session, init, m, leads), MEMBERS))
        jobs = {pool.submit(get_bytes, session, apcp_url(init, member), plans[i][0][b]): (i, j)
                for i, member in enumerate(MEMBERS) for j, b in enumerate(buckets)}
        try:
            for job in as_completed(jobs):  # threads fetch, this one thread decodes
                i, j = jobs[job]
                raw = job.result()
                rain[i, j], step[i, j] = decode(raw, init, MEMBERS[i], buckets[j])
                size[i, j] = len(raw)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    where = ("member", "bucket")
    return xr.Dataset(
        {"rain_mm": ((*where, "lat", "lon"), rain), "message_bytes": (where, size), "step_mm": (where, step),
         "index_bytes": ("member", np.array([p[1] for p in plans], "i4"))},
        coords={"member": list(MEMBERS), "lat": LATS, "lon": LONS,
                "start_hour": ("bucket", [b[0] for b in buckets]), "end_hour": ("bucket", [b[1] for b in buckets])},
        attrs={"init_date": f"{init:%Y-%m-%d}", "source": "NOAA GEFSv12 reforecast, apcp_sfc",
               "seconds": time.perf_counter() - begun})


# ---- files ----

def date_path(init: date, folder: Path = GEFS_DIR) -> Path:
    return folder / f"gefs_{init:%Y%m%d}.nc"


def save(data: xr.Dataset, path: Path, packed: tuple[str, ...] = ("rain_mm",)) -> None:
    """Write beside the target, then rename, so a half-written file never looks finished."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    packing = {"zlib": True, "complevel": 4, "fletcher32": True}  # fletcher32 = checksum, checked on reading
    data.to_netcdf(part, encoding=dict.fromkeys(packed, packing))
    part.replace(path)


def _read(path: Path) -> xr.Dataset:
    """Every value and attribute. xr.open_dataset gives the same but took 1.7 s a file here."""
    with netCDF4.Dataset(path) as f:
        f.set_auto_mask(False)
        parts = {k: (v.dimensions, np.asarray(v[:])) for k, v in f.variables.items()}  # reading tests the checksums
        attrs = {k: f.getncattr(k) for k in f.ncattrs()}
    names = ("member", "lat", "lon", "start_hour", "end_hour")
    return xr.Dataset({k: v for k, v in parts.items() if k not in names},
                      coords={k: parts[k] for k in names}, attrs=attrs)


def load_date(init: date, leads: tuple[int, ...], folder: Path = GEFS_DIR) -> xr.Dataset:
    """One saved start date, checked. Raises OSError, RuntimeError, ValueError or KeyError if it is no good."""
    data = _read(date_path(init, folder))
    if data.attrs["init_date"] != f"{init:%Y-%m-%d}":
        raise ValueError("the file holds a different start date")
    have = set(zip(data["start_hour"].values.tolist(), data["end_hour"].values.tolist(), strict=True))
    if not set(buckets_for(leads)) <= have:
        raise ValueError("the file lacks some buckets")
    if data["member"].values.tolist() != list(MEMBERS):
        raise ValueError("the file does not hold exactly the five members")
    if not (np.array_equal(data["lat"], LATS) and np.array_equal(data["lon"], LONS)):
        raise ValueError("unexpected grid")
    if not np.isfinite(data["rain_mm"].values).all() or (data["rain_mm"].values < 0).any():
        raise ValueError("missing or negative rain")
    return data


def problem_with(init: date, leads: tuple[int, ...], folder: Path = GEFS_DIR) -> str | None:
    """None if the saved file is good, otherwise why not."""
    return problem_in(date_path(init, folder), lambda: load_date(init, leads, folder))


def problem_in(path: Path, load: Callable[[], xr.Dataset]) -> str | None:
    if not path.is_file():
        return "absent"
    try:
        load()
    except (OSError, RuntimeError, ValueError, KeyError) as err:
        return f"damaged: {err}"
    return None


def download(inits: Iterable[date], leads: tuple[int, ...], folder: Path = GEFS_DIR,
             fetch: Callable[[date, tuple[int, ...]], xr.Dataset] = fetch_date) -> pd.DataFrame:
    """Fetch the dates that are not already good. Returns one log row per date.

    Stop it at any time and run it again: only unfinished or damaged dates are fetched.
    """
    return download_each(inits, lambda i: date_path(i, folder), lambda i: load_date(i, leads, folder), lambda i: fetch(i, leads), save)


def download_each(inits: Iterable[date], path_of: Callable[[date], Path], load: Callable[[date], xr.Dataset],
                  fetch: Callable[[date], xr.Dataset], write: Callable[[xr.Dataset, Path], None],
                  gaps: dict[date, str] = KNOWN_GAPS) -> pd.DataFrame:
    """The resumable loop behind `download`, for any kind of file with one per start date."""
    rows = []
    for init in inits:
        before = problem_in(path_of(init), lambda init=init: load(init))
        status, reason = "ok", ""
        if before is not None and init in gaps:
            status, reason = "source gap", gaps[init]
        elif before is not None:
            try:
                write(fetch(init), path_of(init))
            except MissingFile as err:
                status, reason = "missing", str(err)
            except (requests.RequestException, BadDownload, KeyError, ValueError) as err:
                status, reason = "failed", f"{type(err).__name__}: {err}"
        row = {"init_date": init, "status": status, "reason": reason, "megabytes": np.nan, "seconds": np.nan}
        if status == "ok":
            data = load(init)
            row["megabytes"] = sum(int(data[name].sum()) for name in data.data_vars if name.endswith("_bytes")) / 1e6
            row["seconds"] = data.attrs["seconds"]
        rows.append(row)
        note = "kept" if before is None else f"fetched (was {before[:60]})"
        print(f"{init} {status} {reason or note} {row['megabytes']:.1f} MB {row['seconds']:.1f} s", flush=True)
    return pd.DataFrame(rows)


# ---- rain days ----

def daily_rain(data: xr.Dataset, lead: int) -> xr.DataArray:
    """24-hour rain in mm (member, lat, lon), carrying init_date and target_label."""
    hours = zip(data["start_hour"].values.tolist(), data["end_hour"].values.tolist(), strict=True)
    buckets = {b: data["rain_mm"].values[:, k] for k, b in enumerate(hours)}
    init = date.fromisoformat(data.attrs["init_date"])
    straddling = data["start_hour"].values == window_hours(lead)[0] - 3  # the 3-hour bucket and the 6-hour one around it
    tolerance = float(data["step_mm"].values[:, straddling].max()) + 0.001  # one storage step, plus float error
    return xr.DataArray(accumulate(buckets, lead, tolerance), dims=("member", "lat", "lon"),
                        coords={"member": data["member"].values, "lat": LATS, "lon": LONS,
                                "init_date": pd.Timestamp(init), "target_label": pd.Timestamp(target_label(init, lead))})


# ---- one file per year ----

def year_path(year: int, folder: Path = GEFS_DIR) -> Path:
    return folder / f"gefs_daily_{year}.nc"


def season_year(year: int, leads: tuple[int, ...] = (2, 3), folder: Path = GEFS_DIR) -> xr.Dataset:
    """24-hour rain for each June-September rain day (lead, target_label, member, lat, lon).

    A start date without a good file leaves its rain days missing (NaN). Nothing is filled.
    The `missing` attribute lists them, so later steps can report them.
    """
    labels = [d for d in pd.date_range(f"{year}-01-01", f"{year}-12-31") if d.month in SEASON_MONTHS]
    rain = np.full((len(leads), len(labels), len(MEMBERS), len(LATS), len(LONS)), np.nan, "f4")
    inits = np.empty((len(leads), len(labels)), "datetime64[ns]")
    missing = []
    for j, label in enumerate(labels):
        for init, lead in lagged_sources(label.date()):
            if lead not in leads:
                continue
            k = leads.index(lead)
            inits[k, j] = np.datetime64(init, "ns")
            problem = problem_with(init, (lead,), folder)
            if problem is not None:
                missing.append(f"rain day {label:%Y-%m-%d}, lead {lead}, start {init}: {KNOWN_GAPS.get(init, problem)}")
            else:
                day = daily_rain(load_date(init, (lead,), folder), lead)
                if day["target_label"].values != label.to_datetime64():
                    raise ValueError(f"{init}, lead {lead}: the rain day does not match")
                rain[k, j] = day.values
    return xr.Dataset({"rain_mm": (("lead", "target_label", "member", "lat", "lon"), rain)},
                      coords={"lead": list(leads), "target_label": labels, "member": list(MEMBERS), "lat": LATS,
                              "lon": LONS, "init_date": (("lead", "target_label"), inits)},
                      attrs={"source": "NOAA GEFSv12 reforecast, apcp_sfc", "units": "mm in 24 hours", "missing": "\n".join(missing),
                             "target_label_meaning": "IMD label: END of the 24 hours, 08:30 IST"})


def load_year_file(year: int, folder: Path = GEFS_DIR) -> xr.Dataset:
    """A finished year from `season_year`. Missing rain days are NaN, never zero."""
    with xr.open_dataset(year_path(year, folder)) as data:
        return data.load()
