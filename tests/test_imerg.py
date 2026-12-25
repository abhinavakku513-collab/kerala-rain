"""Phase 1B tests. All rain here is synthetic and lives only in this folder."""
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from kerala_rain import imerg

LABEL = date(2005, 7, 26)


def _fine(value=1.0, days=1):
    shape = (days, len(imerg.FINE_LATS), len(imerg.FINE_LONS))
    return xr.DataArray(np.full(shape, value, float), dims=("time", "lat", "lon"), coords={
        "time": pd.date_range("2005-07-26", periods=days), "lat": imerg.FINE_LATS, "lon": imerg.FINE_LONS})


def test_48_images_from_03_utc_the_day_before():
    t = [datetime.fromtimestamp(x / 1000, UTC) for x in imerg.image_times(LABEL)]
    assert len(set(t)) == 48
    assert t[0] == datetime(2005, 7, 25, 3, tzinfo=UTC) and t[-1] == datetime(2005, 7, 26, 2, 30, tzinfo=UTC)


def test_absent_or_repeated_image_makes_the_label_incomplete():
    times = imerg.image_times(LABEL)
    assert imerg.complete_labels([LABEL], times) == [LABEL]
    assert imerg.complete_labels([LABEL], times[1:]) == []
    assert imerg.complete_labels([LABEL], times[1:] + times[1:2]) == []  # still 48 images


def test_incomplete_pixels_are_missing_never_zero():
    got = imerg.daily_rain(np.array([96.0, 94.0, 0.0, 0.0]), np.array([48, 47, 0, 48]))
    assert got[0] == 48 and np.isnan(got[1:3]).all() and got[3] == 0


@pytest.mark.parametrize(("total", "n"), [(-9999.9, 48), (np.nan, 48), (1.0, 49)])
def test_missing_codes_and_repeats_are_refused(total, n):
    with pytest.raises(ValueError):
        imerg.daily_rain(np.array([total]), np.array([n]))


def test_cell_average_matches_a_fine_count():
    """0.025 degrees divides both grids exactly, so counting small squares gives the true average."""
    rain = _fine()
    rain.values[:] = np.random.default_rng(1).gamma(.5, 20, rain.shape)
    small = rain.values[0].repeat(4, axis=0).repeat(4, axis=1)
    lat, lon = 10.25, 76.5
    y, x = round((lat - .125 - imerg.SOUTH) / .025), round((lon - .125 - imerg.WEST) / .025)
    got = float(imerg.to_imd_cells(rain).sel(lat=lat, lon=lon)[0])
    assert got == pytest.approx(small[y:y + 10, x:x + 10].mean())


def test_missing_pixel_spoils_only_the_cells_it_touches():
    rain = _fine()
    rain.loc[{"lat": 10.25, "lon": 76.45}] = np.nan
    got = imerg.to_imd_cells(rain)[0]
    assert int(got.isnull().sum()) == 1 and np.isnan(got.sel(lat=10.25, lon=76.5))
    assert np.nanmax(np.abs(got.values - 1)) < 1e-9


def test_uncovered_cell_is_refused():
    with pytest.raises(ValueError, match="not fully covered"):
        imerg.overlap_weights(imerg.FINE_LATS, np.array([20.0]))


def _dataset(labels):
    shape = (len(labels), len(imerg.FINE_LATS), len(imerg.FINE_LONS))
    dims = ("time", "lat", "lon")
    return xr.Dataset({"rain_mm": (dims, np.ones(shape, "f4")), "half_hours": (dims, np.full(shape, 48, "u2"))},
                      coords={"time": pd.DatetimeIndex(labels), "lat": imerg.FINE_LATS, "lon": imerg.FINE_LONS})


def test_download_keeps_good_months_and_replaces_bad_ones(tmp_path, monkeypatch):
    get_imerg = pytest.importorskip("get_imerg", reason="needs the 'truth' extra", exc_type=ImportError)
    calls = []

    def fake_fetch(labels):
        calls.append(labels[0])
        return _dataset(labels), 0

    monkeypatch.setattr(get_imerg, "fetch", fake_fetch)
    assert get_imerg.fetch_month(2005, 2, tmp_path) == "downloaded"
    assert get_imerg.fetch_month(2005, 2, tmp_path) == "kept" and len(calls) == 1
    path = imerg.month_path(2005, 2, tmp_path)
    path.write_bytes(path.read_bytes()[:3000])  # interrupted copy
    assert get_imerg.fetch_month(2005, 2, tmp_path) == "downloaded"
    get_imerg.save(_dataset(get_imerg.month_labels(2005, 2)[:-1]), path)  # a day short
    assert get_imerg.fetch_month(2005, 2, tmp_path) == "downloaded" and len(calls) == 3


def test_month_with_a_part_day_value_is_refused(tmp_path):
    labels = [d.date() for d in pd.date_range("2005-02-01", "2005-02-28")]
    good = _dataset(labels)
    good.to_netcdf(imerg.month_path(2005, 2, tmp_path))
    assert imerg.load_month(2005, 2, tmp_path).shape[0] == 28
    good["half_hours"][3, 0, 0] = 47
    good.to_netcdf(imerg.month_path(2005, 3, tmp_path))
    with pytest.raises(ValueError, match="dates"):
        imerg.load_month(2005, 3, tmp_path)
    imerg.month_path(2005, 3, tmp_path).replace(imerg.month_path(2005, 2, tmp_path))
    with pytest.raises(ValueError, match="fewer than 48"):
        imerg.load_month(2005, 2, tmp_path)


def _table(rain, days, cells=3):
    return pd.DataFrame({"state": "Kerala", "district": "A", "imd_label": days, "rain_max_mm": rain,
                         "rain_mean_mm": rain, "cells": cells, "cells_missing": 0})


def test_records_join_only_on_the_same_days_and_cells():
    days = pd.date_range("2005-07-01", periods=3)
    both = imerg.add_imerg(_table([1, 2, 3.0], days), _table([4, np.nan, 6], days))
    assert both.rain_max_mm.tolist() == [1, 2, 3] and np.isnan(both.imerg_max_mm[1])
    with pytest.raises(ValueError, match="only one record"):
        imerg.add_imerg(_table([1, 2, 3.0], days), _table([4, 5.0], days[:2]))
    with pytest.raises(ValueError, match="different cells"):
        imerg.add_imerg(_table([1, 2, 3.0], days), _table([4, 5, 6.0], days, cells=4))


@pytest.mark.parametrize("moved", [-1, 0, 2])
def test_shift_test_finds_a_wrong_date(moved):
    import add_imerg
    days = pd.date_range("2005-05-01", "2005-10-31")
    rain = pd.Series(np.random.default_rng(2).gamma(.5, 20, len(days)), days)
    imd = rain.set_axis(days + pd.Timedelta(days=moved))
    got = add_imerg.shift_correlations(rain, imd, pd.date_range("2005-06-01", "2005-09-30"))
    assert max(got, key=got.get) == moved and got[moved] == pytest.approx(1)


def test_comparison_uses_matched_limit_and_dev_years_only():
    import compare_records
    days = pd.date_range("2005-07-01", periods=6)
    part = _table([100, 90, 1, 2, 3, 4.0], days).assign(imerg_max_mm=[50, 2, 40, 1, 0, np.nan], imerg_mean_mm=1.0)
    got = compare_records.compare_district(part, 64.5)
    assert (got["imerg_limit_mm"], got["both"], got["only_imd"], got["only_imerg"]) == (40, 1, 1, 1)
    assert got["days_dropped"] == 1 and got["overlap"] == pytest.approx(1 / 3)
    assert compare_records.compare_district(part, 200)["note"] == "no IMD event"
    late = part.assign(imd_label=pd.date_range("2010-07-01", periods=6))
    assert len(compare_records.dev_kerala(pd.concat([part, late]))) == 6
