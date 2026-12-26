"""Phase 2 tests. All rain here is synthetic; only the index lines are real."""
from datetime import date

import eccodes as ec
import numpy as np
import pandas as pd
import pytest
import requests
import xarray as xr

from kerala_rain import gefs, gefs_index, windows
from kerala_rain.gefs_index import MEMBERS, Message

INIT = date(2005, 7, 1)
# First rows of apcp_sfc_2005070100_c00.grib2.idx and _p01, downloaded 2026-12-25
REAL_IDX = """1:0:d=2005070100:APCP:surface:0-3 hour acc fcst:ENS=low-res ctl
2:471622:d=2005070100:APCP:surface:0-6 hour acc fcst:ENS=low-res ctl
3:1037320:d=2005070100:APCP:surface:6-9 hour acc fcst:ENS=low-res ctl
4:1494425:d=2005070100:APCP:surface:6-12 hour acc fcst:ENS=low-res ctl
5:1796981:d=2005070100:APCP:surface:12-15 hour acc fcst:ENS=low-res ctl
6:2262542:d=2005070100:APCP:surface:12-18 hour acc fcst:ENS=low-res ctl
7:2795218:d=2005070100:APCP:surface:18-21 hour acc fcst:ENS=low-res ctl
8:3261541:d=2005070100:APCP:surface:18-24 hour acc fcst:ENS=low-res ctl
9:3564913:d=2005070100:APCP:surface:24-27 hour acc fcst:ENS=low-res ctl
10:4029382:d=2005070100:APCP:surface:24-30 hour acc fcst:ENS=low-res ctl
"""
REAL_IDX_P01 = "1:0:d=2005070100:APCP:surface:0-3 hour acc fcst:ENS=+1\n2:471622:d=2005070100:APCP:surface:0-6 hour acc fcst:ENS=+1\n"


def test_real_index_lines_are_read():
    lead1 = gefs_index.select(gefs_index.parse_idx(REAL_IDX), 1)
    assert [m.bucket for m in lead1] == [(0, 3), (0, 6), (6, 12), (12, 18), (18, 24), (24, 27)]
    assert (lead1[1].start, lead1[1].end) == (471622, 1037319)
    assert [m.bucket for m in gefs_index.parse_idx(REAL_IDX_P01)] == [(0, 3), (0, 6)]
    with pytest.raises(ValueError, match="unrecognised"):
        gefs_index.parse_idx(REAL_IDX.replace("0-3 hour acc", "3 hour"))


# ---- fetching ----

class Reply:
    def __init__(self, status, body=b"", promised=None):
        self.status_code, self.content = status, body
        self.headers = {"Content-Length": str(len(body) if promised is None else promised)}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class Session:
    """Gives the listed replies in order, and counts the calls."""
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), 0

    def get(self, *_, **__):
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


RANGE = Message((24, 27), 100, 104)


@pytest.fixture
def waits(monkeypatch):
    slept = []
    monkeypatch.setattr(gefs.time, "sleep", slept.append)
    return slept


def test_connection_problems_are_retried_with_growing_waits(waits):
    session = Session(requests.ConnectionError(), Reply(503), Reply(206, b"abc", promised=5), Reply(206, b"abcde"))
    assert gefs.get_bytes(session, "u", RANGE) == b"abcde"
    assert waits == [2, 4, 8]


def test_gives_up_after_four_retries(waits):
    session = Session(*[Reply(503)] * 9)
    with pytest.raises(requests.ConnectionError):
        gefs.get_bytes(session, "u", RANGE)
    assert session.calls == 5


@pytest.mark.parametrize(("reply", "error"), [
    (Reply(200, b"abcde"), gefs.BadDownload),   # the whole file is coming
    (Reply(206, b"abcdef"), gefs.BadDownload),  # wrong range
    (Reply(404), gefs.MissingFile),
])
def test_wrong_replies_are_refused_at_once(waits, reply, error):
    session = Session(reply)
    with pytest.raises(error):
        gefs.get_bytes(session, "u", RANGE)
    assert session.calls == 1 and waits == []


# ---- decoding ----

def _grib(field, **changes):
    """A message laid out like the real ones."""
    h = ec.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    keys = {"centre": "kwbc", "dataDate": 20050701, "dataTime": 0, "productDefinitionTemplateNumber": 11,
            "Ni": 1440, "Nj": 721, "latitudeOfFirstGridPointInDegrees": 90, "latitudeOfLastGridPointInDegrees": -90,
            "longitudeOfFirstGridPointInDegrees": 0, "longitudeOfLastGridPointInDegrees": 359.75,
            "iDirectionIncrementInDegrees": .25, "jDirectionIncrementInDegrees": .25,
            "discipline": 0, "parameterCategory": 1, "parameterNumber": 8, "typeOfStatisticalProcessing": 1,
            "typeOfFirstFixedSurface": 1, "typeOfEnsembleForecast": 3, "perturbationNumber": 2,
            "stepRange": "24-30", "decimalPrecision": 1} | changes
    for k, v in keys.items():
        ec.codes_set(h, k, v)
    ec.codes_set_values(h, field.ravel())
    raw = ec.codes_get_message(h)
    ec.codes_release(h)
    return raw


@pytest.fixture(scope="module")
def field():
    """Rain equals 100 x row + column/10 near Kerala, so any flip or shift shows."""
    f = np.zeros((721, 1440))
    f[280:332, 284:316] = np.arange(52)[:, None] * 10 + np.arange(32)[None, :] / 10
    return f


@pytest.fixture(scope="module")
def message(field):
    return _grib(field)


def test_decode_puts_south_first_and_keeps_places(field, message):
    rain, step = gefs.decode(message, INIT, "p02", (24, 30))
    assert rain.shape == (len(gefs.LATS), len(gefs.LONS)) == (53, 33) and step == pytest.approx(.1)
    i, j = np.flatnonzero(gefs.LATS == 10.25)[0], np.flatnonzero(gefs.LONS == 76.5)[0]
    assert rain[i, j] == pytest.approx(field[round((90 - 10.25) * 4), round(76.5 * 4)], abs=.051)


@pytest.mark.parametrize(("init", "member", "bucket", "key"), [
    (date(2005, 7, 2), "p02", (24, 30), "dataDate"),
    (INIT, "p01", (24, 30), "number"),
    (INIT, "p02", (24, 27), "endStep"),
])
def test_message_that_is_not_the_one_requested_is_refused(message, init, member, bucket, key):
    with pytest.raises(gefs.BadDownload, match=key):
        gefs.decode(message, init, member, bucket)


def test_wrong_variable_and_cut_message_are_refused(field, message):
    with pytest.raises(gefs.BadDownload, match="shortName"):
        gefs.decode(_grib(field, parameterNumber=1), INIT, "p02", (24, 30))
    with pytest.raises(gefs.BadDownload, match="complete"):
        gefs.decode(message[:-10], INIT, "p02", (24, 30))


def test_grid_that_does_not_match_imd_is_refused(monkeypatch):
    monkeypatch.setattr(gefs, "LATS", gefs.LATS + .01)
    with pytest.raises(ValueError, match="do not match"):
        gefs.crop(np.zeros((721, 1440)))


# ---- files, resuming and damage ----

def _dataset(init, leads):
    buckets, where = gefs.buckets_for(leads), ("member", "bucket")
    rain = np.random.default_rng(init.toordinal()).gamma(.5, 10, (5, len(buckets), len(gefs.LATS), len(gefs.LONS)))
    n = np.ones((5, len(buckets)))
    return xr.Dataset(
        {"rain_mm": ((*where, "lat", "lon"), rain.astype("f4")), "message_bytes": (where, n), "step_mm": (where, n),
         "index_bytes": ("member", np.ones(5))},
        coords={"member": list(MEMBERS), "lat": gefs.LATS, "lon": gefs.LONS,
                "start_hour": ("bucket", [b[0] for b in buckets]), "end_hour": ("bucket", [b[1] for b in buckets])},
        attrs={"init_date": f"{init:%Y-%m-%d}", "seconds": 1.0})


DATES = [date(2005, 7, d) for d in (1, 2, 3)]


def test_interrupted_download_resumes(tmp_path):
    calls = []

    def stopped_on_second(init, leads):
        calls.append(init)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return _dataset(init, leads)

    with pytest.raises(KeyboardInterrupt):
        gefs.download(DATES, (2,), tmp_path, stopped_on_second)
    assert [p.name for p in tmp_path.iterdir()] == ["gefs_20050701.nc"]
    log = gefs.download(DATES, (2,), tmp_path, stopped_on_second)
    assert calls == [DATES[0], DATES[1], DATES[1], DATES[2]] and set(log["status"]) == {"ok"}


def test_half_written_file_is_not_finished(tmp_path, monkeypatch):
    def cut_off(self, path, **_):
        path.write_bytes(b"half")
        raise KeyboardInterrupt

    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        m.setattr(xr.Dataset, "to_netcdf", cut_off)
        gefs.save(_dataset(INIT, (2,)), gefs.date_path(INIT, tmp_path))
    assert gefs.problem_with(INIT, (2,), tmp_path) == "absent"


@pytest.mark.parametrize("how", ["cut", "one byte", "other date", "missing value"])
def test_damaged_file_is_detected_and_replaced(tmp_path, how):
    good, path = _dataset(INIT, (2,)), gefs.date_path(INIT, tmp_path)
    if how == "other date":
        good.attrs["init_date"] = "2005-07-02"
    if how == "missing value":
        good["rain_mm"][0, 0, 0, 0] = np.nan
    gefs.save(good, path)
    raw = bytearray(path.read_bytes())
    if how == "cut":
        path.write_bytes(raw[:len(raw) // 2])
    if how == "one byte":
        raw[len(raw) // 2] ^= 0xFF
        path.write_bytes(raw)
    assert gefs.problem_with(INIT, (2,), tmp_path).startswith("damaged")
    assert gefs.download([INIT], (2,), tmp_path, _dataset)["status"].tolist() == ["ok"]
    assert gefs.problem_with(INIT, (2,), tmp_path) is None


def test_file_without_the_needed_lead_is_not_good(tmp_path):
    gefs.save(_dataset(INIT, (2,)), gefs.date_path(INIT, tmp_path))
    assert "lacks" in gefs.problem_with(INIT, (2, 3), tmp_path)


def test_missing_and_failed_dates_are_logged_and_leave_no_file(tmp_path):
    def fetch(init, leads):
        if init == DATES[0]:
            raise gefs.MissingFile("not there")
        if init == DATES[1]:
            raise gefs.BadDownload("HTTP 200 instead of 206")
        return _dataset(init, leads)

    log = gefs.download(DATES, (2,), tmp_path, fetch)
    assert log["status"].tolist() == ["missing", "failed", "ok"]
    assert "not there" in log["reason"][0] and "206" in log["reason"][1]
    assert [p.name for p in tmp_path.iterdir()] == ["gefs_20050703.nc"]


# ---- rain days ----

def test_neighbouring_leads_share_a_bucket():
    assert len(gefs.buckets_for((2,))) == 6 and len(gefs.buckets_for((2, 3))) == 11


@pytest.mark.parametrize("lead", [1, 2, 3])
def test_daily_rain_sums_the_right_hours(lead):
    hourly = np.random.default_rng(1).gamma(.3, 5, (75, 5, len(gefs.LATS), len(gefs.LONS)))
    data = _dataset(INIT, (1, 2, 3))
    for k, (a, b) in enumerate(gefs.buckets_for((1, 2, 3))):
        data["rain_mm"][:, k] = hourly[a:b].sum(axis=0)
    got = gefs.daily_rain(data, lead)
    start, end = windows.window_hours(lead)
    np.testing.assert_allclose(got, hourly[start:end].sum(axis=0), rtol=1e-4)
    assert (got["init_date"].dt.day, got["target_label"].dt.day) == (1, 1 + lead)


def test_daily_rain_allows_one_storage_step_and_no_more():
    data = _dataset(INIT, (2,))
    data["rain_mm"][:] = 0
    data["step_mm"][:] = .2
    data["rain_mm"][:, 0] = .19  # hours 24-27, while 24-30 was cut down from .19 to 0
    assert float(gefs.daily_rain(data, 2).max()) == 0
    data["step_mm"][:] = .1
    with pytest.raises(ValueError, match="smaller than the 3-hour"):
        gefs.daily_rain(data, 2)


# ---- Gate B script ----

def _forecast(days, leads=(2, 3)):
    rows = [{"state": "Kerala", "district": "A", "target_label": d, "lead": k, "member": m,
             "rain_max_mm": 100.0 if (k == 2 and m == "c00") or (k == 3 and m != "c00") else 1.0}
            for k in leads for d in days[k] for m in MEMBERS]
    return pd.DataFrame(rows)


def test_extra_members_are_compared_on_shared_days_only():
    import gate_b
    days = pd.date_range("2005-07-03", periods=4)
    got = gate_b.chances(_forecast({2: days[:3], 3: days[1:]}), 64.5)
    assert got["target_label"].tolist() == list(days[1:3])
    assert got.filter(like="member").iloc[0].tolist() == pytest.approx([.2, .8, .5])


def test_weekly_interval_keeps_weeks_whole():
    import gate_b
    days = pd.Series(pd.date_range("2005-07-04", periods=28).repeat(14))  # four whole weeks
    assert gate_b.weekly_interval(pd.Series(1.0, days.index), days) == (1, 1)
    alternate = pd.Series(np.where(days.dt.isocalendar().week % 2, 1.0, -1.0), days.index)
    low, high = gate_b.weekly_interval(alternate, days)
    assert low == -1 and high == 1  # rows as independent would give about +-0.1


def test_bucket_test_separates_storage_steps_from_a_real_fault():
    import gate_b
    rain = np.zeros((1, 5, len(gate_b.BUCKETS), 2, 2))
    step = np.full((1, 5, len(gate_b.BUCKETS)), .1)
    rain[:, :, gate_b.BUCKETS.index((24, 27))] = .09  # 6-hour bucket stays 0: cut down from .09
    assert gate_b.bucket_table(rain, step)["beyond_one_step"].tolist() == [0, 0, 0]
    rain[0, 0, gate_b.BUCKETS.index((24, 27)), 0, 0] = .3
    assert gate_b.bucket_table(rain, step)["beyond_one_step"].tolist() == [0, 1, 0]


def test_copied_member_is_noticed():
    import gate_b
    rain = np.random.default_rng(1).gamma(.5, 10, (2, 5, len(gate_b.BUCKETS), 3, 3))
    assert gate_b.member_table(rain)["identical_pairs"].sum() == 0
    rain[1, 4, 6] = rain[1, 0, 6]
    assert gate_b.member_table(rain)["identical_pairs"].sum() == 1


def test_season_starts_include_late_may_and_share_dates():
    import gefs_pilot
    alone, together = (gefs_pilot.season_starts(x) for x in ((2,), (2, 3)))
    assert len(alone) == 2440 and alone[0] == (date(2000, 5, 30), (2,)) and alone[-1] == (date(2019, 9, 28), (2,))
    assert len(together) == 2460 and together[0] == (date(2000, 5, 29), (3,))
    assert sum(use == (2, 3) for _, use in together) == 2420


# ---- full download and yearly files ----

def _consistent(init):
    """Buckets summed from hourly rain, so each 6-hour bucket contains its 3-hour one."""
    data = _dataset(init, (2, 3))
    hourly = np.random.default_rng(init.toordinal()).gamma(.3, 5, (75, 5, len(gefs.LATS), len(gefs.LONS)))
    for k, (a, b) in enumerate(gefs.buckets_for((2, 3))):
        data["rain_mm"][:, k] = hourly[a:b].sum(axis=0)
    return data


def test_year_file_keeps_gaps_and_right_dates(tmp_path):
    for init in (date(2005, 6, 1), date(2005, 6, 2)):  # rain days 3-4 June (lead 2), 4-5 June (lead 3)
        gefs.save(_consistent(init), gefs.date_path(init, tmp_path))
    gefs.save(gefs.season_year(2005, (2, 3), tmp_path), gefs.year_path(2005, tmp_path))
    got = gefs.load_year_file(2005, tmp_path)
    assert got.sizes["target_label"] == 122
    have = got["rain_mm"].notnull().all(["member", "lat", "lon"])
    days = {k: got["target_label"].values[have.sel(lead=k)].astype("datetime64[D]").astype(str).tolist() for k in (2, 3)}
    assert days == {2: ["2005-06-03", "2005-06-04"], 3: ["2005-06-04", "2005-06-05"]}
    assert int(got["rain_mm"].isnull().any(["member", "lat", "lon"]).sum()) == 2 * 122 - 4
    want = gefs.daily_rain(_consistent(date(2005, 6, 1)), 3)
    np.testing.assert_allclose(got["rain_mm"].sel(lead=3, target_label="2005-06-04"), want, rtol=1e-6)
    assert str(got["init_date"].sel(lead=3, target_label="2005-06-04").values)[:10] == "2005-06-01"


def test_stopped_run_still_writes_a_log(tmp_path, monkeypatch):
    import get_gefs
    monkeypatch.setattr(get_gefs, "STARTS", [(d, (2,)) for d in DATES])
    monkeypatch.setattr(get_gefs, "LOG", tmp_path / "log.csv")
    monkeypatch.setattr(get_gefs, "problem_with", lambda init, leads: None if init == DATES[0] else "absent")

    def stopped(inits, leads):
        raise KeyboardInterrupt

    monkeypatch.setattr(get_gefs, "download", stopped)
    with pytest.raises(KeyboardInterrupt):
        get_gefs.run(None)
    assert pd.read_csv(tmp_path / "log.csv")["status"].tolist() == ["ok", "not reached", "not reached"]


def test_odd_year_is_flagged():
    import check_gefs
    usual = pd.Series([10, 11, 9, 10.5, 9.5, 10.2, 9.8, 30])
    assert check_gefs.odd_years(usual).tolist() == [False] * 7 + [True]


def test_shift_test_refuses_locked_years(monkeypatch):
    import check_gefs
    monkeypatch.setattr(check_gefs, "SHIFT_YEARS", (2009, 2010))
    with pytest.raises(PermissionError):
        check_gefs.shift_forecast(pd.DataFrame())


def test_known_gap_is_skipped_openly_and_never_filled(tmp_path):
    gap = date(2006, 9, 15)
    assert gap in gefs.KNOWN_GAPS
    asked = []

    def fetch(init, leads):
        asked.append(init)
        return _consistent(init)

    log = gefs.download([date(2006, 9, 14), gap, date(2006, 9, 16)], (2, 3), tmp_path, fetch)
    assert log["status"].tolist() == ["ok", "source gap", "ok"] and "p01" in log["reason"][1]
    assert gap not in asked and not gefs.date_path(gap, tmp_path).exists()
    year = gefs.season_year(2006, (2, 3), tmp_path)
    assert year["rain_mm"].sel(lead=2, target_label="2006-09-17").isnull().all()
    assert year["rain_mm"].sel(lead=3, target_label="2006-09-18").isnull().all()
    assert year["rain_mm"].sel(lead=2, target_label="2006-09-18").notnull().all()  # the next start is fine
    noted = [m for m in year.attrs["missing"].splitlines() if "p01" in m]
    assert [m[:27] for m in noted] == ["rain day 2006-09-17, lead 2", "rain day 2006-09-18, lead 3"]


def test_a_new_missing_file_is_not_passed_off_as_a_known_gap(tmp_path):
    def fetch(init, leads):
        raise gefs.MissingFile("not there")

    assert gefs.download([INIT], (2,), tmp_path, fetch)["status"].tolist() == ["missing"]
