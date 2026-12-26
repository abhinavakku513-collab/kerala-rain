"""The 2021-2025 rain download, with made-up files and no network."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from kerala_rain import imerg
from kerala_rain import observations as obs

new = pytest.importorskip("get_new_rain", reason="needs the 'truth' extra", exc_type=ImportError)


def _imd(folder, year):
    days = obs.expected_bytes(year) // (4 * len(obs.GRID_LATS) * len(obs.GRID_LONS))
    np.ones((days, len(obs.GRID_LATS), len(obs.GRID_LONS)), "f4").tofile(obs.imd_path(year, folder))


def _imerg(folder, year, month, hole=False):
    start = pd.Timestamp(year, month, 1)
    days = pd.date_range(start, start + pd.offsets.MonthEnd(0))
    shape, dims = (len(days), len(imerg.FINE_LATS), len(imerg.FINE_LONS)), ("time", "lat", "lon")
    rain = np.ones(shape, "f4")
    if hole:
        rain[0, 0, 0] = np.nan
    xr.Dataset({"rain_mm": (dims, rain), "half_hours": (dims, np.full(shape, 48, "u2"))},
               coords={"time": days, "lat": imerg.FINE_LATS, "lon": imerg.FINE_LONS}).to_netcdf(imerg.month_path(year, month, folder))


def test_only_the_new_seasons_are_asked_for(monkeypatch, tmp_path):
    years, months = [], []
    monkeypatch.setattr(new, "IMD_DIR", tmp_path)
    monkeypatch.setattr(new, "fetch_year", lambda y: years.append(y) or "downloaded")
    monkeypatch.setattr(new, "download", lambda m: months.extend(m) or 0)
    monkeypatch.setattr(new.ee, "Initialize", lambda **_: None)
    monkeypatch.setattr(new, "problems", list)
    assert new.main() == 0
    assert years == [2021, 2022, 2023, 2024, 2025]
    assert len(months) == 20 and {y for y, _ in months} == set(years) and {m for _, m in months} == {6, 7, 8, 9}


def test_a_failed_imd_year_does_not_stop_the_others(monkeypatch, tmp_path):
    def fetch(year):
        if year == 2022:
            raise new.DownloadError("offline")
        return "downloaded"

    monkeypatch.setattr(new, "IMD_DIR", tmp_path)
    monkeypatch.setattr(new, "fetch_year", fetch)
    assert new.get_imd_years() == [2022]


def test_absent_damaged_and_incomplete_files_are_listed(monkeypatch, tmp_path):
    monkeypatch.setattr(new, "NEW_YEARS", (2021, 2022))
    monkeypatch.setattr(new, "MONTHS", [(2021, 6), (2021, 7), (2021, 8)])
    _imd(tmp_path, 2021)
    obs.imd_path(2022, tmp_path).write_bytes(b"x" * 5000)
    _imerg(tmp_path, 2021, 6)
    _imerg(tmp_path, 2021, 7, hole=True)
    found = new.problems(tmp_path, tmp_path)
    assert [f.split(":")[0] for f in found] == ["IMD 2022", "IMERG 2021-07", "IMERG 2021-08"]
    assert "1 missing pixel-days" in found[1]
