"""Tests for the operational downloader. All rain and fields are synthetic; no network is used."""
from datetime import date

import get_operational as script
import numpy as np
import pandas as pd
import pytest
import requests
from test_extra_fields import instant

from kerala_rain import extra_fields as ex
from kerala_rain import gefs
from kerala_rain import gefs_operational as op
from kerala_rain.gefs_index import MEMBERS

INIT = date(2022, 7, 1)
BUCKETS = gefs.buckets_for(op.LEADS)
WIND = {"discipline": 0, "parameterCategory": 2, "parameterNumber": 2, "typeOfFirstFixedSurface": 100, "scaleFactorOfFirstFixedSurface": 0,
        "scaledValueOfFirstFixedSurface": 85000, "stepRange": "39", "dataDate": 20220701, "value": 12}


def index_text(url: str) -> str:
    """The lines of one made-up hourly file."""
    hour = int(url.split(".f")[1][:3])
    lines = ["UGRD:850 mb:39 hour fcst"] if "pgrb2ap5" in url else [f"APCP:surface:{a}-{b} hour acc fcst" for a, b in BUCKETS if b == hour]
    if hour == 39 and "pgrb2sp25" in url:
        lines += ["CAPE:surface:39 hour fcst", "PWAT:entire atmosphere (considered as a single layer):39 hour fcst"]
    return "".join(f"{n}:{n * 100}:d=2022070100:{line}:ENS=+1\n" for n, line in enumerate([*lines, "TMP:surface:39 hour fcst"], 1))


@pytest.fixture
def archive(monkeypatch):
    """A made-up archive. Each message is its own label, and its value says which member and hours it is."""
    asked = []

    def get(session, url, message=None):
        asked.append(url)
        if message is None:
            return index_text(url.removesuffix(".idx")).encode()
        line = next(x for x in index_text(url).splitlines() if int(x.split(":")[1]) == message.start)
        return f"{url.split('/ge')[-1][:3]}|{line}".encode()

    def value(raw, member, tail):
        assert raw.decode().startswith(member) and tail in raw.decode()
        return np.full((len(gefs.LATS), len(gefs.LONS)), MEMBERS.index(member) + 1.0)

    monkeypatch.setattr(op, "get_bytes", get)
    monkeypatch.setattr(op, "decode", lambda raw, init, m, b: (value(raw, m, f"APCP:surface:{b[0]}-{b[1]} hour") * (b[1] - b[0]), 0.1))
    monkeypatch.setattr(op, "decode_extra", lambda raw, init, m, n: value(raw, m, ex.FIELDS[n].index))
    monkeypatch.setattr(op, "decode_wind", lambda raw, init, m: -value(raw, m, "UGRD:850 mb"))
    return asked


# ---- addresses, index and wind ----

def test_addresses_are_the_real_ones():
    start = "https://noaa-gefs-pds.s3.amazonaws.com/gefs.20220701/00/atmos/"
    assert op.url_for(INIT, "c00", (48, 54)) == start + "pgrb2sp25/gec00.t00z.pgrb2s.0p25.f054"
    assert op.url_for(INIT, "p04", "cape_jkg") == start + "pgrb2sp25/gep04.t00z.pgrb2s.0p25.f039"
    assert op.url_for(INIT, "p04", op.WIND) == start + "pgrb2ap5/gep04.t00z.pgrb2a.0p50.f039"
    with pytest.raises(ValueError, match="member"):
        op.url_for(INIT, "p05", (48, 54))


def test_absent_or_repeated_bucket_is_refused():
    text = index_text(op.url_for(INIT, "c00", (24, 30)))
    assert op.find(text, (24, 30)).bucket == (24, 30)
    for bad, count in ((text, "0 lines"), (text.replace("24-30", "24-27") * 2, "2 lines")):
        with pytest.raises(KeyError, match=count):
            op.find(bad, (24, 27))


def test_wind_is_interpolated_in_straight_lines_to_the_right_places():
    lats, lons = 90 - 0.5 * np.arange(361), 0.5 * np.arange(720)
    out = op.half_to_quarter(3 * lats[:, None] + 0.1 * lons[None, :])  # a slope is reproduced exactly
    assert out == pytest.approx(3 * gefs.LATS[:, None] + 0.1 * gefs.LONS[None, :])
    spike = np.zeros((361, 720))
    spike[160, 152] = 8.0  # 10N 76E
    r, c = np.searchsorted(gefs.LATS, 10), np.searchsorted(gefs.LONS, 76)
    assert op.half_to_quarter(spike)[r - 1:r + 2, c - 1:c + 2].tolist() == [[2, 4, 2], [4, 8, 4], [2, 4, 2]]


def test_wind_on_another_grid_is_refused():
    with pytest.raises(gefs.BadDownload, match="Ni is 1440"):
        op.decode_wind(instant(WIND), INIT, "p02")


def test_only_the_approved_years_are_fetched():
    for year in (2019, 2020, 2026):
        with pytest.raises(PermissionError):
            op.fetch_operational(date(year, 7, 1))


# ---- one start date ----

def test_every_message_lands_in_its_own_place_and_later_steps_can_read_it(archive, tmp_path):
    log = op.download_operational([INIT], tmp_path)
    data = op.load_operational(INIT, tmp_path)
    assert log["status"].tolist() == ["ok"] and log["megabytes"][0] > 0 and len(archive) == 5 * (13 + 14)
    for i in range(5):
        assert (data["pwat_mm"][i] == i + 1).all() and (data["u850_ms"][i] == -i - 1).all()
    for lead in op.LEADS:  # 1 mm an hour for the first member, 2 for the second
        day = gefs.daily_rain(data, lead)
        assert (day.values == 24 * np.arange(1, 6)[:, None, None]).all() and day["target_label"] == pd.Timestamp(2022, 7, 1 + lead)
    cells = pd.DataFrame({"state": "Kerala", "district": "A", "lat": [10.0], "lon": [76.0]})
    assert ex.district_features(data, cells)["fc2_u850_ms"][0] == -3


def test_absent_index_line_fails_the_whole_date_and_leaves_no_file(archive, tmp_path, monkeypatch):
    good = op.get_bytes
    monkeypatch.setattr(op, "get_bytes", lambda s, u, m=None: good(s, u, m).replace(b"CAPE:surface", b"CAPE:other") if m is None else good(s, u, m))
    log = op.download_operational([INIT], tmp_path)
    assert log["status"].tolist() == ["failed"] and "cape_jkg" in log["reason"][0] and not list(tmp_path.iterdir())


# ---- resuming, retrying and listing ----

DAYS = [date(2022, 7, d) for d in (1, 2, 3)]


@pytest.fixture
def broken(archive, monkeypatch):
    """Set `broken[date] = [errors]`: each try at that date raises the next one, then it works."""
    plans, tried, good = {}, [], op.fetch_operational

    def fetch(init):
        tried.append(init)
        if plans.get(init):
            raise plans[init].pop(0)
        return good(init)

    monkeypatch.setattr(script, "download_operational", lambda inits, folder: op.download_operational(inits, folder, fetch))
    monkeypatch.setattr(script, "online", lambda: True)
    monkeypatch.setattr(script.time, "sleep", lambda s: None)
    return plans, tried


def test_stopped_run_resumes_and_a_damaged_file_is_replaced(broken, tmp_path):
    plans, tried = broken
    plans[DAYS[1]] = [KeyboardInterrupt()]
    with pytest.raises(KeyboardInterrupt):
        script.run(DAYS, tmp_path / "log.csv", tmp_path / "f")
    assert pd.read_csv(tmp_path / "log.csv")["status"].tolist() == ["ok", "not reached", "not reached"]
    assert script.run(DAYS, tmp_path / "log.csv", tmp_path / "f")["status"].tolist() == ["ok"] * 3
    assert tried == [DAYS[0], DAYS[1], DAYS[1], DAYS[2]]
    path = gefs.date_path(DAYS[0], tmp_path / "f")
    path.write_bytes(path.read_bytes()[:-500])
    script.run(DAYS, tmp_path / "log.csv", tmp_path / "f")
    assert tried[4:] == [DAYS[0]]


def test_lost_connection_waits_then_fetches_the_same_date(broken, tmp_path, monkeypatch, capsys):
    plans, tried = broken
    plans[DAYS[1]] = [requests.ConnectionError("no Wi-Fi")]
    answers = iter([False, False, False, True])
    monkeypatch.setattr(script, "online", lambda: next(answers, True))
    log = script.run(DAYS, tmp_path / "log.csv", tmp_path / "f")
    assert log["status"].tolist() == ["ok"] * 3 and tried == [DAYS[0], DAYS[1], DAYS[1], DAYS[2]]
    assert "Connection is back" in capsys.readouterr().out


def test_connection_that_never_returns_stops_with_a_log(broken, tmp_path, monkeypatch):
    plans, _ = broken
    plans[DAYS[1]] = [requests.ConnectionError("no Wi-Fi")]
    monkeypatch.setattr(script, "online", lambda: False)
    with pytest.raises(ConnectionError, match="3 hours"):
        script.run(DAYS, tmp_path / "log.csv", tmp_path / "f")
    assert pd.read_csv(tmp_path / "log.csv")["status"].tolist() == ["ok", "not reached", "not reached"]


def test_failed_dates_are_tried_again_and_the_rest_are_listed(broken, tmp_path, capsys):
    plans, tried = broken
    plans[DAYS[0]] = [gefs.BadDownload("cut short")]
    plans[DAYS[1]] = [gefs.BadDownload("bad")] * script.ROUNDS
    plans[DAYS[2]] = [gefs.MissingFile("not there")]
    log = script.run(DAYS, tmp_path / "log.csv", tmp_path / "f")
    assert log["status"].tolist() == ["ok", "failed", "missing"] and [tried.count(d) for d in DAYS] == [2, script.ROUNDS, 1]
    capsys.readouterr()
    assert script.report(log) == 1
    said = capsys.readouterr().out
    assert "2 dates are missing" in said and "2022-07-02" in said and "2022-07-03" in said and "2022-07-01" not in said
    assert script.report(log[:1]) == 0 and "Nothing is missing" in capsys.readouterr().out


def test_progress_counts_saved_dates(broken, tmp_path, capsys):
    script.run(DAYS[:2], tmp_path / "log.csv", tmp_path / "f")
    capsys.readouterr()
    script.show_progress(DAYS, tmp_path / "f")
    said = capsys.readouterr().out
    assert "2 of 3 start dates saved" in said and "1 left" in said


def test_start_dates_cover_the_five_seasons():
    assert len(script.STARTS) == len(set(script.STARTS)) == 615 and set(script.SAMPLE) <= set(script.STARTS)
    for year in op.OPERATIONAL_YEARS:
        season = [d for d in script.STARTS if d.year == year]
        assert (season[0], season[-1], len(season)) == (date(year, 5, 29), date(year, 9, 28), 123)
