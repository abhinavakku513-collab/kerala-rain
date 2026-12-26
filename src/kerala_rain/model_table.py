"""The model table: one row per forecast start date and district.

Only values that are the same in every split belong here. Anything learned from
training years (climatology, rain descriptions, scaling, similarity weights, IMERG
event limits) lives in `split_features.py`. docs/DATA_DICTIONARY.md explains every column.
"""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
import xarray as xr

from .config import MAIN_LEAD, SEASON_MONTHS, THRESHOLDS_MM
from .observations import ROOT
from .windows import last_usable_observation

TABLE_FILE = ROOT / "data" / "interim" / "model_table.parquet"
LAG_LEAD = 3               # the previous day's forecast for the same rain day
NEARBY_DEG = 0.5           # how far a storm may be out of place
UPWIND_COLUMNS = 4         # 1 degree of cells just west of the district
OBSERVED_DAYS = (3, 7)
TERRAIN = ("elev_mean_m", "relief_m", "coast_km")

TAGS = {limit: str(int(limit)) for limit in THRESHOLDS_MM}  # 64.5 -> "64"
FORECAST_PARTS = ("mean_mm", "max_mm", "min_mm", "spread_mm", *(f"members_{t}" for t in TAGS.values()),
                  "upwind_mm", "nearby_mean_mm", "nearby_max_mm")

KEYS = ("init_date", "target_label", "year", "state", "district")
TARGETS = ("imd_max_mm", "imerg_max_mm", *(f"imd_event_{t}" for t in TAGS.values()))
FEATURES = {
    "forecast": tuple(f"fc{MAIN_LEAD}_{p}" for p in FORECAST_PARTS),
    "previous_day_forecast": tuple(f"fc{LAG_LEAD}_{p}" for p in FORECAST_PARTS),
    "observed": tuple(f"obs_{n}day_mm" for n in OBSERVED_DAYS),
    "place_and_season": (*TERRAIN, "season_day"),
}
COLUMNS = (*KEYS, *TARGETS, *(name for group in FEATURES.values() for name in group))


# ---- which grid cells each feature uses ----

def positions(wanted: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Place of each coordinate in the grid. Refuses one that is not there."""
    at = np.rint((np.asarray(wanted) - grid[0]) / 0.25).astype(int)
    if (at < 0).any() or (at >= len(grid)).any() or np.abs(grid[at] - wanted).max() > 1e-6:
        raise ValueError("a cell lies outside the forecast box")
    return at


def district_masks(group: pd.DataFrame, lats: np.ndarray, lons: np.ndarray) -> dict[str, np.ndarray]:
    """True where a cell counts: inside the district, nearby (district included), or just upwind."""
    rows, cols = positions(group["lat"], lats), positions(group["lon"], lons)
    reach = round(NEARBY_DEG / 0.25)
    if (min(rows.min(), cols.min()) < reach or rows.max() + reach >= len(lats) or cols.max() + reach >= len(lons)
            or cols.min() < UPWIND_COLUMNS):
        raise ValueError("the nearby or upwind area leaves the forecast box")
    inside = np.zeros((len(lats), len(lons)), bool)
    inside[rows, cols] = True
    y, x = np.meshgrid(lats, lons, indexing="ij")
    gap = np.min([np.hypot(y - lats[r], x - lons[c]) for r, c in zip(rows, cols, strict=True)], axis=0)
    upwind = np.zeros_like(inside)
    upwind[rows.min():rows.max() + 1, cols.min() - UPWIND_COLUMNS:cols.min()] = True
    return {"inside": inside, "nearby": gap <= NEARBY_DEG + 1e-9, "upwind": upwind}


# ---- features ----

def forecast_features(rain: np.ndarray, masks: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Features for one district and lead from (day, member, lat, lon) rain. A missing day stays NaN.

    Each member's district value is its highest cell, exactly as the target is defined.
    """
    # GEFS stores steps of 0.01 mm or more. Without rounding, 115.6 held in 32 bits falls just below 115.6.
    picked = {name: np.round(rain[..., mask].astype("f8"), 2) for name, mask in masks.items()}
    member, nearby = picked["inside"].max(axis=-1), picked["nearby"].max(axis=-1)
    gone = np.isnan(member).any(axis=1)
    out = {"mean_mm": member.mean(axis=1), "max_mm": member.max(axis=1), "min_mm": member.min(axis=1),
           "spread_mm": member.std(axis=1, ddof=1)}
    for limit, tag in TAGS.items():
        out[f"members_{tag}"] = np.where(gone, np.nan, (member >= limit).sum(axis=1))
    return out | {"upwind_mm": picked["upwind"].mean(axis=(1, 2)),
                  "nearby_mean_mm": nearby.mean(axis=1), "nearby_max_mm": nearby.max(axis=1)}


def observed_features(imd_mean: pd.Series, inits: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """IMD district-mean rain added over the 3 and 7 days ending at the last label known at the start."""
    if not imd_mean.index.equals(pd.date_range(imd_mean.index[0], imd_mean.index[-1])):
        raise ValueError("observed days are missing, repeated or out of order")
    last = imd_mean.index.get_indexer(pd.DatetimeIndex([last_usable_observation(d) for d in inits]))
    if (last < max(OBSERVED_DAYS) - 1).any():
        raise ValueError("not enough observed days before a start date")
    values = imd_mean.to_numpy()
    return {f"obs_{n}day_mm": np.stack([values[last - k] for k in range(n)]).sum(axis=0) for n in OBSERVED_DAYS}


def year_rows(forecast: xr.Dataset, daily: dict[tuple[str, str], pd.DataFrame], cells: pd.DataFrame) -> pd.DataFrame:
    """All rows of one season, including those whose forecast is missing."""
    labels = pd.DatetimeIndex(forecast["target_label"].values)
    rain = {lead: forecast["rain_mm"].sel(lead=lead).transpose("target_label", "member", "lat", "lon").values
            for lead in (MAIN_LEAD, LAG_LEAD)}
    inits = pd.DatetimeIndex(forecast["init_date"].sel(lead=MAIN_LEAD).values)
    parts = []
    for (state, district), group in cells.groupby(["state", "district"], sort=True):
        seen = daily[state, district]
        truth = seen.reindex(labels)
        part = {"init_date": inits, "target_label": labels, "year": labels.year,
                             "state": state, "district": district, "imd_max_mm": truth["rain_max_mm"].to_numpy(),
                             "imerg_max_mm": truth["imerg_max_mm"].to_numpy()}
        masks = district_masks(group, forecast["lat"].values, forecast["lon"].values)
        for lead, values in rain.items():
            part |= {f"fc{lead}_{name}": column for name, column in forecast_features(values, masks).items()}
        parts.append(pd.DataFrame(part | observed_features(seen["rain_mean_mm"], inits)))
    return pd.concat(parts, ignore_index=True)


def build_table(forecasts: Iterable[xr.Dataset], daily: pd.DataFrame, cells: pd.DataFrame,
                terrain: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(table, dropped rows) from one forecast dataset per season. A row without a main forecast is dropped and returned, never filled.

    The previous day's forecast can still be missing: it stays NaN.
    """
    by_place = {place: rows.set_index("imd_label").sort_index() for place, rows in daily.groupby(["state", "district"])}
    table = pd.concat([year_rows(f, by_place, cells) for f in forecasts], ignore_index=True)
    if table[["imd_max_mm", "imerg_max_mm"]].isna().any().any():
        raise ValueError("missing observed rain: drop and report those days first")
    for limit, tag in TAGS.items():
        table[f"imd_event_{tag}"] = (table["imd_max_mm"] >= limit).astype("int8")
    first = pd.to_datetime({"year": table["year"], "month": SEASON_MONTHS[0], "day": 1})
    table["season_day"] = (table["target_label"] - first).dt.days + 1
    table = table.merge(terrain, on=["state", "district"], how="left", validate="many_to_one")
    if table[list(TERRAIN)].isna().any().any():
        raise ValueError("a district has no terrain")
    table = table[list(COLUMNS)].sort_values(["init_date", "state", "district"], ignore_index=True)
    gone = table[f"fc{MAIN_LEAD}_mean_mm"].isna()
    kept = table[~gone].reset_index(drop=True)
    counts = [c for c in COLUMNS if c.startswith(f"fc{MAIN_LEAD}_members_")]
    return kept.astype(dict.fromkeys(counts, "int8")), table[gone].reset_index(drop=True)
