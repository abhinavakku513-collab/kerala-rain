"""Download IMD 0.25 degree daily rainfall, one file a year, into data/raw/imd.

Safe to rerun: a year is fetched only if its file is absent or the wrong size.
imdlib alone skips any file above 1 KB, so a damaged file would never be repaired.

    python scripts/get_imd.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import imdlib
import requests
from imdlib.util import DataNotAvailableError, DownloadError

from kerala_rain.observations import IMD_DIR, YEARS, expected_bytes, imd_path

ATTEMPTS = 3


def is_complete(path: Path, year: int) -> bool:
    return path.is_file() and path.stat().st_size == expected_bytes(year)


def fetch_year(year: int, folder: Path = IMD_DIR) -> str:
    """Return 'kept' or 'downloaded'. Raises if the year cannot be fetched."""
    path = imd_path(year, folder)
    if is_complete(path, year):
        return "kept"
    path.unlink(missing_ok=True)
    for attempt in range(1, ATTEMPTS + 1):
        try:
            imdlib.get_data("rain", year, year, file_dir=str(folder))
            break
        except (requests.RequestException, DownloadError) as err:
            if attempt == ATTEMPTS:
                raise
            print(f"{year}: attempt {attempt} failed ({err}); retrying")
            time.sleep(5 * attempt)
    if not is_complete(path, year):
        raise DownloadError(f"{year}: file is absent or the wrong size after download")
    return "downloaded"


def main() -> int:
    IMD_DIR.mkdir(parents=True, exist_ok=True)
    failed = []
    for year in YEARS:
        try:
            print(f"{year}: {fetch_year(year)}, {imd_path(year).stat().st_size:,} bytes", flush=True)
        except (requests.RequestException, DownloadError, DataNotAvailableError) as err:
            failed.append(year)
            print(f"{year}: FAILED: {err}", flush=True)
    print(f"{len(YEARS) - len(failed)} of {len(YEARS)} years complete; failed: {failed or 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
