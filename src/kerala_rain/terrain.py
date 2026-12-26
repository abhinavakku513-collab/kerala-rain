"""Terrain descriptions of each district, from NOAA ETOPO 2022.

These never change with time, so they are safe to store in the model table.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import shapely
import xarray as xr
from scipy import ndimage
from scipy.spatial import cKDTree

from .observations import ROOT

ETOPO_FILE = ROOT / "data" / "raw" / "etopo" / "etopo2022_60s_south_india.nc"
ETOPO_BOX = (5, 21, 69, 83)  # south, north, west, east: reaches both coasts
POINTS_PER_DEGREE = 60
EARTH_KM = 6371.0


def load_etopo(path: Path = ETOPO_FILE) -> xr.DataArray:
    """Height in metres (lat, lon), south to north. Negative is below sea level."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} is absent: run scripts/get_etopo.py")
    with xr.open_dataset(path) as data:
        height = data["height_m"].load()
    south, north, west, east = ETOPO_BOX
    for name, low, high in (("lat", south, north), ("lon", west, east)):
        centres = low + (np.arange((high - low) * POINTS_PER_DEGREE) + 0.5) / POINTS_PER_DEGREE
        if height.sizes[name] != len(centres) or not np.allclose(height[name], centres, atol=1e-6):
            raise ValueError(f"unexpected {name} points")
    if not (height > -12000).all() or not (height < 9000).all():
        raise ValueError("impossible or missing heights")
    return height


def open_sea(height: np.ndarray) -> np.ndarray:
    """True for points at or below 0 m that connect to the south-west corner of the map.

    Low ground and lakes that do not touch the sea are left out.
    """
    if height[0, 0] > 0:
        raise ValueError("the south-west corner must be sea")
    regions, _ = ndimage.label(height <= 0)
    return regions == regions[0, 0]


def on_sphere(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Points on a unit sphere, so that nearest means nearest on the ground."""
    la, lo = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def terrain_table(districts, height: xr.DataArray) -> pd.DataFrame:
    """One row per district. Land means inside the district AND above 0 m.

    elev_mean_m: mean height. relief_m: 90th minus 10th percentile of height.
    coast_km: distance to the nearest open sea on either coast, averaged over the land points.
    """
    v = height.values
    lon, lat = np.meshgrid(height["lon"].values, height["lat"].values)
    sea = open_sea(v)
    tree = cKDTree(on_sphere(lat[sea], lon[sea]))
    rows = []
    for _, d in districts.iterrows():
        land = shapely.contains_xy(d.geometry, lon, lat) & (v > 0)
        if not land.any():
            raise ValueError(f"{d['DISTRICT']}: no land points")
        chord, _ = tree.query(on_sphere(lat[land], lon[land]))
        low, high = np.percentile(v[land], [10, 90])
        rows.append({"state": d["ST_NM"], "district": d["DISTRICT"], "elev_mean_m": float(v[land].mean(dtype="f8")),
                     "relief_m": float(high - low), "coast_km": float((2 * np.arcsin(chord / 2)).mean() * EARTH_KM)})
    return pd.DataFrame(rows)
