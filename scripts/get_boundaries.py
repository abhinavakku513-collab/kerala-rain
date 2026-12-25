"""Download the DataMeet Census 2011 district shapefile (CC BY 2.5 India).

Safe to rerun: files already present are kept, and the result is always checked.

    python scripts/get_boundaries.py
"""
from __future__ import annotations

import geopandas as gpd
import requests

from kerala_rain.districts import study_districts
from kerala_rain.observations import BOUNDARY_FILE

BASE_URL = "https://raw.githubusercontent.com/datameet/maps/master/Districts/Census_2011/"
SUFFIXES = (".shp", ".shx", ".dbf", ".prj")
EXPECTED_DISTRICTS = 641


def main() -> None:
    BOUNDARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    for suffix in SUFFIXES:
        path = BOUNDARY_FILE.with_suffix(suffix)
        if path.is_file() and path.stat().st_size:
            print(f"{path.name}: kept, {path.stat().st_size:,} bytes")
            continue
        reply = requests.get(BASE_URL + path.name, timeout=120)
        reply.raise_for_status()
        part = path.with_name(path.name + ".part")
        part.write_bytes(reply.content)
        part.replace(path)
        print(f"{path.name}: downloaded, {path.stat().st_size:,} bytes")

    shapes = gpd.read_file(BOUNDARY_FILE)
    if len(shapes) != EXPECTED_DISTRICTS or shapes.crs.to_epsg() != 4326:
        raise ValueError(f"unexpected shapefile: {len(shapes)} districts, {shapes.crs}")
    print(f"{len(shapes)} districts, EPSG:4326, {len(study_districts(shapes))} study districts found")


if __name__ == "__main__":
    main()
