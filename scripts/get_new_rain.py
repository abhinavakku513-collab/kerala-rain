"""Download IMD and IMERG rain for the extra test, June to September 2021-2025.

Same files, checks and folders as `get_imd.py` and `get_imerg.py`, but only for the new
years, so nothing from 2000-2019 is opened or changed. IMD comes as whole-year files.
IMERG takes the Final run only. Safe to rerun: good files are kept. It prints counts of
missing values, never rain amounts, and it opens no forecast.

Sign in to Earth Engine first, as for `get_imerg.py`. Run it after the forecast download.

    python scripts/get_new_rain.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import ee
import requests
from get_imd import fetch_year
from get_imerg import ENDPOINT, download
from imdlib.util import DataNotAvailableError, DownloadError

from kerala_rain.config import SEASON_MONTHS
from kerala_rain.frozen_test import NEW_YEARS
from kerala_rain.imerg import IMERG_DIR, load_month
from kerala_rain.observations import IMD_DIR, load_year

MONTHS = [(y, m) for y in NEW_YEARS for m in SEASON_MONTHS]


def get_imd_years() -> list[int]:
    """Fetch each new year. Returns the years that failed."""
    IMD_DIR.mkdir(parents=True, exist_ok=True)
    failed = []
    for year in NEW_YEARS:
        try:
            print(f"IMD {year}: {fetch_year(year)}", flush=True)
        except (requests.RequestException, DownloadError, DataNotAvailableError) as err:
            failed.append(year)
            print(f"IMD {year}: FAILED: {err}", flush=True)
    return failed


def problems(imd: Path = IMD_DIR, imerg: Path = IMERG_DIR) -> list[str]:
    """Open every file with the project's own checks (dates, grid, missing codes, 48 half-hours)."""
    out = []
    for year in NEW_YEARS:
        try:
            load_year(year, imd)
        except (OSError, ValueError) as err:
            out.append(f"IMD {year}: {err}")
    for year, month in MONTHS:
        try:
            gaps = int(load_month(year, month, imerg).isnull().sum())
        except (OSError, ValueError) as err:
            out.append(f"IMERG {year}-{month:02d}: {err}")
        else:
            if gaps:
                out.append(f"IMERG {year}-{month:02d}: {gaps} missing pixel-days")
    return out


def main() -> int:
    get_imd_years()
    ee.Initialize(opt_url=ENDPOINT)
    download(MONTHS)
    found = problems()
    print("\n".join(found) if found else f"DONE: {len(NEW_YEARS)} IMD years and {len(MONTHS)} IMERG months are ready")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
