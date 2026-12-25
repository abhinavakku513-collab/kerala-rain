"""Which 0.25-degree grid cells belong to which district."""
from __future__ import annotations

import numpy as np
import pandas as pd
from shapely.geometry import box

from .config import HELPERS, KERALA, MIN_CELL_FRACTION

HALF = 0.125


def study_districts(shapes):
    """The 33 study districts, chosen by state AND name.

    District names repeat across India, so never filter by name alone.
    """
    wanted = {("Kerala", d) for d in KERALA} | {(s, d) for s, ds in HELPERS.items() for d in ds}
    keys = list(zip(shapes["ST_NM"], shapes["DISTRICT"], strict=True))
    out = shapes[[k in wanted for k in keys]]
    if len(out) != len(wanted):
        raise ValueError(f"expected {len(wanted)} districts, found {len(out)}")
    return out


def cell_table(districts, lats, lons, min_fraction: float = MIN_CELL_FRACTION) -> pd.DataFrame:
    """One row per (state, district, cell) where at least `min_fraction` of the cell is inside.

    A cell can belong to two districts. That is intended, and it is one reason
    neighbouring districts must never be treated as independent.
    """
    if districts.duplicated(["ST_NM", "DISTRICT"]).any():
        raise ValueError("duplicate state and district")
    lats, lons = np.asarray(lats, float), np.asarray(lons, float)
    rows = []
    for _, d in districts.iterrows():
        x0, y0, x1, y1 = d.geometry.bounds
        for la in lats[(lats >= y0 - HALF) & (lats <= y1 + HALF)]:
            for lo in lons[(lons >= x0 - HALF) & (lons <= x1 + HALF)]:
                c = box(lo - HALF, la - HALF, lo + HALF, la + HALF)
                f = c.intersection(d.geometry).area / c.area
                if f >= min_fraction:
                    rows.append((d["ST_NM"], d["DISTRICT"], float(la), float(lo), f))
    return pd.DataFrame(rows, columns=["state", "district", "lat", "lon", "fraction"])
