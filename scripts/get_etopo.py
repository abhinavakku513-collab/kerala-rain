"""Download only our region of NOAA ETOPO 2022 (60 arc-second surface height, CC0).

NOAA's server cuts out the box, so the 478 MB global file is never fetched.
Safe to rerun: a good file is kept.

    python scripts/get_etopo.py
"""
from __future__ import annotations

import numpy as np
import requests
import xarray as xr

from kerala_rain.terrain import ETOPO_BOX, ETOPO_FILE, POINTS_PER_DEGREE, load_etopo

URL = ("https://www.ngdc.noaa.gov/thredds/dodsC/global/ETOPO2022/60s/60s_surface_elev_netcdf/"
       "ETOPO_2022_v1_60s_N90W180_surface.nc")


def request_url() -> str:
    """Rows run south to north from 90S and columns west to east from 180W."""
    south, north, west, east = ETOPO_BOX
    rows = f"[{(90 + south) * POINTS_PER_DEGREE}:1:{(90 + north) * POINTS_PER_DEGREE - 1}]"
    cols = f"[{(180 + west) * POINTS_PER_DEGREE}:1:{(180 + east) * POINTS_PER_DEGREE - 1}]"
    return f"{URL}.dods?z{rows}{cols}".replace("[", "%5B").replace("]", "%5D")


def read_dods(body: bytes) -> xr.Dataset:
    """OPeNDAP reply: a text header, then each array as its length twice and big-endian numbers."""
    header, mark, data = body.partition(b"\nData:\n")
    if not mark or b"Float32 z[" not in header:
        raise ValueError(f"not the expected reply: {body[:200]!r}")
    south, north, west, east = ETOPO_BOX
    shape = ((north - south) * POINTS_PER_DEGREE, (east - west) * POINTS_PER_DEGREE)
    arrays, at = [], 0
    for size, kind in ((shape[0] * shape[1], ">f4"), (shape[0], ">f8"), (shape[1], ">f8")):
        if np.frombuffer(data, ">i4", 2, at).tolist() != [size, size]:
            raise ValueError("an array in the reply has the wrong length")
        arrays.append(np.frombuffer(data, kind, size, at + 8).astype(kind[1:]))
        at += 8 + size * int(kind[-1])
    if at != len(data):
        raise ValueError("the reply is longer than expected")
    height, lat, lon = arrays
    return xr.Dataset({"height_m": (("lat", "lon"), height.reshape(shape))}, coords={"lat": lat, "lon": lon},
                      attrs={"source": URL, "vertical_datum": "EGM2008"})


def main() -> None:
    if ETOPO_FILE.is_file():
        print(f"{ETOPO_FILE.name}: kept")
    else:
        reply = requests.get(request_url(), timeout=120)
        reply.raise_for_status()
        ETOPO_FILE.parent.mkdir(parents=True, exist_ok=True)
        part = ETOPO_FILE.with_name(ETOPO_FILE.name + ".part")
        read_dods(reply.content).to_netcdf(part)
        part.replace(ETOPO_FILE)
        print(f"{ETOPO_FILE.name}: downloaded, {len(reply.content) / 1e6:.1f} MB")
    height = load_etopo()
    print(f"{height.shape} points, {float(height.min()):.0f} to {float(height.max()):.0f} m")


if __name__ == "__main__":
    main()
