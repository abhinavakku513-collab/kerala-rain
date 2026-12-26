"""Rebuild random table rows from the raw files with separate, plain code, and compare.

    python scripts/trace_rows.py

5 rows are written out value by value. 150 more are compared silently. Raw means the IMD
.grd file, the per-date GEFS buckets and the 0.1 degree IMERG months. The district cell list is shared.
For 2010-2019 this only confirms copying and arithmetic; forecasts are never compared with rain.
"""
from __future__ import annotations

from datetime import date, timedelta
from functools import cache

import geopandas as gpd
import netCDF4
import numpy as np
import pandas as pd

from kerala_rain.config import SEED
from kerala_rain.districts import cell_table, study_districts
from kerala_rain.gefs import date_path
from kerala_rain.imerg import month_path
from kerala_rain.model_table import TABLE_FILE
from kerala_rain.observations import BOUNDARY_FILE, GRID_LATS, GRID_LONS, ROOT, imd_path

SHOWN, SILENT = 5, 150
EXACT = 1e-9          # float64 arithmetic in a different order
IMERG_EXACT = 1e-6
OUT = ROOT / "reports" / "trace_rows.csv"
LIMITS = {"64": 64.5, "115": 115.6, "204": 204.5}
SIGNS = {2: {(24, 30): 1, (24, 27): -1, (30, 36): 1, (36, 42): 1, (42, 48): 1, (48, 51): 1},
         3: {(48, 54): 1, (48, 51): -1, (54, 60): 1, (60, 66): 1, (66, 72): 1, (72, 75): 1}}


@cache
def imd_year(year: int) -> np.ndarray:
    return np.fromfile(imd_path(year), "<f4").reshape(-1, 129, 135)


def imd_cells(label: date, cells: list[tuple[float, float]]) -> np.ndarray:
    day = imd_year(label.year)[label.timetuple().tm_yday - 1]
    return np.array([day[round((la - 6.5) * 4), round((lo - 66.5) * 4)] for la, lo in cells], "f8")


def gefs_total(init: date, lead: int) -> np.ndarray:
    """(member, lat, lon), summed bucket by bucket."""
    with netCDF4.Dataset(date_path(init)) as f:
        hours = list(zip(f["start_hour"][:].tolist(), f["end_hour"][:].tolist(), strict=True))
        total = sum(sign * np.asarray(f["rain_mm"][:, hours.index(b)], "f8") for b, sign in SIGNS[lead].items())
    return np.round(np.maximum(total, 0), 2)


def imerg_cell(label: date, la: float, lo: float) -> float:
    """Mean of 100 small squares, each 0.025 degrees wide, inside the 0.25 degree cell."""
    with netCDF4.Dataset(month_path(label.year, label.month)) as f:
        day = np.asarray(f["rain_mm"][label.day - 1], "f8")
        lats, lons = np.asarray(f["lat"][:]), np.asarray(f["lon"][:])
    small = -0.125 + 0.0125 + 0.025 * np.arange(10)
    rows = [int(np.abs(lats - (la + s)).argmin()) for s in small]
    cols = [int(np.abs(lons - (lo + s)).argmin()) for s in small]
    return float(day[np.ix_(rows, cols)].mean())


def rebuild(row: pd.Series, cells: list[tuple[float, float]], with_imerg: bool) -> dict[str, float]:
    init = row["init_date"].date()
    label = init + timedelta(days=2)
    rain = imd_cells(label, cells).max()
    out = {"imd_max_mm": rain, **{f"imd_event_{t}": float(rain >= v) for t, v in LIMITS.items()},
           "season_day": (label - date(label.year, 6, 1)).days + 1}
    past = [imd_cells(init - timedelta(days=k), cells).mean() for k in range(1, 8)]
    out |= {"obs_3day_mm": sum(past[:3]), "obs_7day_mm": sum(past)}
    if with_imerg:
        out["imerg_max_mm"] = max(imerg_cell(label, la, lo) for la, lo in cells)
    box = [(7 + 0.25 * i, 71 + 0.25 * j) for i in range(53) for j in range(33)]
    west, south, north = min(lo for _, lo in cells), min(la for la, _ in cells), max(la for la, _ in cells)
    near = [p for p in box if any((p[0] - la) ** 2 + (p[1] - lo) ** 2 <= 0.25 for la, lo in cells)]
    upwind = [p for p in box if south <= p[0] <= north and west - 1 <= p[1] < west]
    for lead in (2, 3):
        total = gefs_total(label - timedelta(days=lead), lead)

        def at(points, total=total):
            return np.array([[total[m, round((la - 7) * 4), round((lo - 71) * 4)] for la, lo in points] for m in range(5)])
        member, nearby = at(cells).max(axis=1), at(near).max(axis=1)
        mean = member.sum() / 5
        out |= {f"fc{lead}_mean_mm": mean, f"fc{lead}_max_mm": max(member), f"fc{lead}_min_mm": min(member),
                f"fc{lead}_spread_mm": (((member - mean) ** 2).sum() / 4) ** 0.5,
                **{f"fc{lead}_members_{t}": sum(v >= limit for v in member) for t, limit in LIMITS.items()},
                f"fc{lead}_upwind_mm": at(upwind).mean(), f"fc{lead}_nearby_mean_mm": nearby.sum() / 5,
                f"fc{lead}_nearby_max_mm": max(nearby)}
    return out


def main() -> None:
    table = pd.read_parquet(TABLE_FILE)
    cells = cell_table(study_districts(gpd.read_file(BOUNDARY_FILE)), GRID_LATS, GRID_LONS)
    places = {k: list(zip(g["lat"], g["lon"], strict=True)) for k, g in cells.groupby(["state", "district"])}
    usable = table.dropna()  # rows without a previous-day forecast cannot be traced in full
    picked = usable.sample(SHOWN + SILENT, random_state=SEED)
    shown, compared, worst = [], 0, 0.0
    for n, (_, row) in enumerate(picked.iterrows()):
        for name, raw in rebuild(row, places[row["state"], row["district"]], n < SHOWN).items():
            gap = abs(float(row[name]) - float(raw))
            allowed = IMERG_EXACT if name == "imerg_max_mm" else EXACT
            if not gap <= allowed:
                raise SystemExit(f"STOP: {row['district']} {row['init_date']:%Y-%m-%d} {name}: table {row[name]}, raw {raw}")
            compared, worst = compared + 1, max(worst, gap)
            if n < SHOWN:
                shown.append({"init_date": row["init_date"], "target_label": row["target_label"], "state": row["state"],
                              "district": row["district"], "column": name, "table": row[name], "raw": raw, "matches": True})
        if n < SHOWN:
            last = row["init_date"].date() - timedelta(days=1)
            print(f"{row['district']}, start {row['init_date']:%Y-%m-%d}, rain day {row['target_label']:%Y-%m-%d}: all match. "
                  f"Observed rain used: {last - timedelta(days=6)} to {last}")
    pd.DataFrame(shown).to_csv(OUT, index=False, float_format="%.6f")
    print(f"{len(picked)} rows, {compared} values compared, all match; largest difference {worst:.1e} mm")


if __name__ == "__main__":
    main()
