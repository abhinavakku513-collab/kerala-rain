"""Phase 1 tests. All rain here is synthetic and lives only in this folder."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from kerala_rain import episodes
from kerala_rain import observations as obs


def _rain(values, lats=(10.0,), lons=(76.0, 76.25), start="2004-02-28"):
    values = np.asarray(values, float).reshape(-1, len(lats), len(lons))
    time = pd.date_range(start, periods=len(values))
    return xr.DataArray(values, dims=("time", "lat", "lon"), coords={"time": time, "lat": list(lats), "lon": list(lons)})


def _cells(rows):
    return pd.DataFrame(rows, columns=["state", "district", "lat", "lon"])


TWO_CELLS = _cells([("Kerala", "A", 10.0, 76.0), ("Kerala", "A", 10.0, 76.25)])


def _write_year(folder, year, fill=1.0):
    days = 366 if year % 4 == 0 else 365
    a = np.full((days, 129, 135), fill, dtype="<f4")
    a[:, 0, 0] = -999
    a[59, 14, 38] = 70.0  # 10.0N 76.0E on day 60: 29 Feb in a leap year, 1 Mar otherwise
    a.tofile(obs.imd_path(year, folder))


def test_district_maximum_and_mean():
    t = obs.district_daily(_rain([[10, 70], [5, 1]]), TWO_CELLS)
    assert t.rain_max_mm.tolist() == [70, 5] and t.rain_mean_mm.tolist() == [40, 3]
    assert t.cells.tolist() == [2, 2]


def test_missing_cell_makes_the_district_missing_not_zero():
    t = obs.district_daily(_rain([[10, np.nan], [5, 1]]), TWO_CELLS)
    assert np.isnan(t.rain_max_mm[0]) and np.isnan(t.rain_mean_mm[0])
    assert t.cells_missing.tolist() == [1, 0] and t.rain_max_mm[1] == 5


def test_surviving_missing_code_is_refused():
    with pytest.raises(ValueError, match="negative rain"):
        obs.district_daily(_rain([[10, -999]]), TWO_CELLS)


def test_cell_outside_the_grid_is_refused():
    with pytest.raises(KeyError):
        obs.district_daily(_rain([[1, 2]]), _cells([("Kerala", "A", 12.0, 76.0)]))


def test_same_district_name_in_two_states_stays_separate():
    cells = _cells([("Maharashtra", "Raigarh", 10.0, 76.0), ("Chhattisgarh", "Raigarh", 10.0, 76.25)])
    t = obs.district_daily(_rain([[3, 8]]), cells).set_index("state")
    assert t.rain_max_mm.to_dict() == {"Maharashtra": 3, "Chhattisgarh": 8}


@pytest.mark.parametrize(("year", "label"), [(2004, "2004-02-29"), (2005, "2005-03-01")])
def test_real_file_layout_and_leap_years(tmp_path, year, label):
    _write_year(tmp_path, year)
    rain = obs.load_year(year, tmp_path)
    assert rain.sizes["time"] == (366 if year == 2004 else 365)
    assert np.isnan(rain.values[:, 0, 0]).all() and float(rain.min()) == 1
    t = obs.district_daily(rain, _cells([("Kerala", "A", 10.0, 76.0)])).set_index("imd_label")
    assert t.rain_max_mm.idxmax() == pd.Timestamp(label)


def test_leap_year_file_without_29_feb_is_refused(tmp_path):
    np.zeros((365, 129, 135), dtype="<f4").tofile(obs.imd_path(2004, tmp_path))
    with pytest.raises(FileNotFoundError):
        obs.load_year(2004, tmp_path)


def test_wrong_dates_and_wrong_grid_are_refused():
    days = pd.date_range("2004-01-01", "2004-12-31")
    grid = {"time": days, "lat": obs.GRID_LATS, "lon": obs.GRID_LONS}
    good = xr.DataArray(np.zeros((366, 129, 135), "f4"), dims=("time", "lat", "lon"), coords=grid)
    obs.check_rain(good, 2004)
    with pytest.raises(ValueError, match="dates"):
        obs.check_rain(good.sel(time=days != "2004-02-29"), 2004)
    with pytest.raises(ValueError, match="lat"):
        obs.check_rain(good.assign_coords(lat=obs.GRID_LATS + 0.25), 2004)


def test_download_keeps_good_files_and_replaces_damaged_ones(tmp_path, monkeypatch):
    import get_imd
    _write_year(tmp_path, 2005)
    calls = []

    def fake_download(var, start, end, file_dir):
        calls.append(start)
        _write_year(tmp_path, start)

    monkeypatch.setattr(get_imd.imdlib, "get_data", fake_download)
    assert get_imd.fetch_year(2005, tmp_path) == "kept" and calls == []
    obs.imd_path(2005, tmp_path).write_bytes(b"x" * 5000)  # over 1 KB, so imdlib alone would keep it
    assert get_imd.fetch_year(2005, tmp_path) == "downloaded" and calls == [2005]


def _daily(rows):
    return pd.DataFrame(rows, columns=["imd_label", "rain_max_mm"]).assign(
        imd_label=lambda d: pd.to_datetime(d["imd_label"]))


def test_gaps_change_episodes_but_not_events():
    daily = _daily([("2005-07-01", 64.5), ("2005-07-01", 90), ("2005-07-02", 70), ("2005-07-03", 64.4),
                    ("2005-07-04", 80), ("2005-07-20", 80)])
    got = {g: episodes.count_events(daily, 64.5, g) for g in (0, 1, 2)}
    assert [got[g]["events"] for g in got] == [5, 5, 5]
    assert [got[g]["episodes"] for g in got] == [4, 3, 2]
    assert [got[g]["longest_episode_days"] for g in got] == [1, 2, 4]
    assert episodes.count_events(daily, 500, 2)["episodes"] == 0


def test_missing_days_are_not_counted_as_dry():
    with pytest.raises(ValueError, match="missing"):
        episodes.count_events(_daily([("2005-07-01", np.nan)]), 64.5, 2)


def test_gate_picks_the_highest_threshold_that_passes_every_window():
    import gate_a
    assert gate_a.WINDOWS[0] == (2003, 2004, 2005) and gate_a.WINDOWS[-1] == (2016, 2017, 2018)
    index = pd.MultiIndex.from_product([[2], [64.5, 115.6, 204.5]])
    assert gate_a.main_threshold(pd.DataFrame({"passes": [True, True, False]}, index), 2) == 115.6
    assert gate_a.main_threshold(pd.DataFrame({"passes": [False] * 3}, index), 2) is None


def test_clustering_counts_only_consecutive_dates():
    import gate_a
    daily = _daily([("2005-07-01", 90), ("2005-07-02", 90), ("2005-07-03", 1), ("2005-07-04", 90),
                    ("2006-07-01", 1), ("2015-07-01", 90)])  # 2015 is not a development year
    got = gate_a.clustering(daily, 64.5)
    assert got == {"any_day": 0.6, "day_after_event": 0.5,
                   "two_days_after_with_quiet_day_between": 1.0, "cases_with_quiet_day_between": 1}


def test_clustering_refuses_missing_days():
    import gate_a
    with pytest.raises(ValueError, match="missing"):
        gate_a.clustering(_daily([("2005-07-01", 90), ("2005-07-02", np.nan)]), 64.5)


def test_gate_refuses_absent_days_and_missing_rain():
    import gate_a

    from kerala_rain.config import KERALA
    days = pd.date_range("2000-01-01", "2019-12-31")
    full = pd.MultiIndex.from_product([["Kerala"], KERALA, days], names=["state", "district", "imd_label"])
    daily = pd.DataFrame({"rain_max_mm": 1.0}, index=full).reset_index()
    assert len(gate_a.kerala_season(daily)) == 14 * 122 * 20
    lost = (daily["district"] == "Idukki") & (daily["imd_label"] == "2018-08-16")
    with pytest.raises(ValueError, match="absent"):
        gate_a.kerala_season(daily[~lost])
    with pytest.raises(ValueError, match="missing"):
        gate_a.kerala_season(daily.assign(rain_max_mm=daily["rain_max_mm"].mask(lost)))


def test_dry_day_needs_every_district_present():
    import check_imd
    daily = _daily([("2005-07-01", 0), ("2005-07-01", 0), ("2005-07-02", 0), ("2005-07-02", np.nan)])
    assert check_imd.dry_days(daily).strftime("%Y-%m-%d").tolist() == ["2005-07-01"]
