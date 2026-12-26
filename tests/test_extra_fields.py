"""Tests for the extra comparison. All fields and rain here are synthetic; only one index line is real."""
from datetime import date

import eccodes as ec
import numpy as np
import pandas as pd
import pytest
import run_extra
import xarray as xr
from test_model_table import build

from kerala_rain import baselines as bl
from kerala_rain import borrowing as bo
from kerala_rain import extra_fields as ex
from kerala_rain import gefs
from kerala_rain.gefs_index import MEMBERS
from kerala_rain.splits import split_for

INIT = date(2005, 7, 1)
PWAT = {"parameterCategory": 1, "parameterNumber": 3, "typeOfFirstFixedSurface": 200, "productDefinitionTemplateNumber": 1, "stepRange": "39"}
# The hour 39 row is real (pwat_eatm_2005071500_c00.grib2.idx, 2026-12-26). Its two neighbours have made-up byte positions.
IDX = """12:5075000:d=2005071500:PWAT:entire atmosphere (considered as a single layer):36 hour fcst:ENS=low-res ctl
13:5514833:d=2005071500:PWAT:entire atmosphere (considered as a single layer):39 hour fcst:ENS=low-res ctl
14:5960000:d=2005071500:PWAT:entire atmosphere (considered as a single layer):42 hour fcst:ENS=low-res ctl
"""


def instant(keys: dict) -> bytes:
    """Rain messages are totals over hours; these fields hold at one moment."""
    h = ec.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    base = {"centre": "kwbc", "dataDate": 20050701, "dataTime": 0, "productDefinitionTemplateNumber": 1, "Ni": 1440, "Nj": 721,
            "latitudeOfFirstGridPointInDegrees": 90, "latitudeOfLastGridPointInDegrees": -90, "longitudeOfFirstGridPointInDegrees": 0,
            "longitudeOfLastGridPointInDegrees": 359.75, "iDirectionIncrementInDegrees": .25, "jDirectionIncrementInDegrees": .25,
            "discipline": 0, "typeOfEnsembleForecast": 3, "perturbationNumber": 2, "decimalPrecision": 1}
    for k, v in (base | {k: v for k, v in keys.items() if k != "value"}).items():
        ec.codes_set(h, k, v)
    ec.codes_set_values(h, np.full(721 * 1440, float(keys.get("value", 50))))
    raw = ec.codes_get_message(h)
    ec.codes_release(h)
    return raw


def dataset(init, value=None) -> xr.Dataset:
    rng = np.random.default_rng(init.toordinal())
    shape = (5, len(gefs.LATS), len(gefs.LONS))
    return xr.Dataset({n: (("member", "lat", "lon"), (rng.uniform(1, 60, shape) if value is None else np.full(shape, value)).astype("f4")) for n in ex.FIELDS}
                      | {"message_bytes": (("field", "member"), np.ones((3, 5))), "index_bytes": (("field", "member"), np.ones((3, 5)))},
                      coords={"member": list(MEMBERS), "lat": gefs.LATS, "lon": gefs.LONS},
                      attrs={"init_date": f"{init:%Y-%m-%d}", "forecast_hour": 39, "seconds": 1.0})


# ---- index and messages ----

def test_the_hour_39_line_is_found_with_its_bytes():
    got = ex.find_message(IDX, "pwat_mm")
    assert (got.start, got.end) == (5514833, 5959999)


def test_absent_or_repeated_lines_are_refused():
    with pytest.raises(KeyError, match="0 lines"):
        ex.find_message(IDX, "u850_ms")
    with pytest.raises(KeyError, match="2 lines"):
        ex.find_message(IDX + IDX, "pwat_mm")


def test_only_the_requested_message_is_accepted():
    assert ex.decode_extra(instant(PWAT), INIT, "p02", "pwat_mm") == pytest.approx(50)
    for changes, key in (({"stepRange": "36"}, "Step"), ({"perturbationNumber": 3}, "number"), ({"dataDate": 20050702}, "dataDate")):
        with pytest.raises(gefs.BadDownload, match=key):
            ex.decode_extra(instant(PWAT | changes), INIT, "p02", "pwat_mm")
    with pytest.raises(gefs.BadDownload):
        ex.decode_extra(instant(PWAT), INIT, "p02", "cape_jkg")
    with pytest.raises(gefs.BadDownload, match="outside"):
        ex.decode_extra(instant(PWAT | {"value": 900}), INIT, "p02", "pwat_mm")


def test_only_the_approved_fields_and_years_are_fetched():
    for init in (date(1999, 6, 1), date(2020, 6, 1)):
        with pytest.raises(PermissionError):
            ex.fetch_extra(init)
    assert {f.file for f in ex.FIELDS.values()} == {"pwat_eatm", "cape_sfc", "ugrd_pres"} and ex.HOUR == 39
    from get_extra import WANTED, WANTED_TEST
    assert {d.year for d in WANTED_TEST} == set(range(2010, 2020)) and len(WANTED_TEST) == len(set(WANTED_TEST)) == 1220
    assert {d.year for d in WANTED} == set(range(2000, 2010)) and len(WANTED) == len(set(WANTED)) == 1219
    assert date(2006, 9, 15) not in WANTED


# ---- files ----

def test_interrupted_download_resumes_and_damage_is_replaced(tmp_path):
    days, asked = [date(2005, 7, d) for d in (1, 2, 3)], []

    def fetch(init):
        asked.append(init)
        if len(asked) == 2:
            raise KeyboardInterrupt
        return dataset(init)

    with pytest.raises(KeyboardInterrupt):
        ex.download_extra(days, tmp_path, fetch)
    raw = bytearray(ex.extra_path(days[0], tmp_path).read_bytes())
    assert set(ex.download_extra(days, tmp_path, fetch)["status"]) == {"ok"} and asked == [days[0], days[1], days[1], days[2]]
    raw[len(raw) // 2] ^= 0xFF
    ex.extra_path(days[0], tmp_path).write_bytes(raw)
    ex.download_extra(days, tmp_path, fetch)
    assert asked[4:] == [days[0]]


def test_missing_date_is_logged_and_never_filled(tmp_path):
    def fetch(init):
        raise gefs.MissingFile("not there")

    assert ex.download_extra([INIT], tmp_path, fetch)["status"].tolist() == ["missing"] and not list(tmp_path.iterdir())


def test_out_of_range_file_is_not_good(tmp_path):
    gefs.save(dataset(INIT, 500.0), ex.extra_path(INIT, tmp_path), tuple(ex.FIELDS))
    with pytest.raises(ValueError, match="out of range"):
        ex.load_extra(INIT, tmp_path)


def test_log_never_calls_an_unfetched_date_ok(tmp_path, monkeypatch):
    import get_extra
    days = [date(2005, 7, d) for d in (1, 2, 3)]
    monkeypatch.setattr(get_extra, "download_extra", lambda inits: pd.DataFrame([{"init_date": inits[0], "status": "ok", "reason": ""}]))
    get_extra.run(days, days[1:], tmp_path / "log.csv", limit=1)
    log = pd.read_csv(tmp_path / "log.csv")
    assert log["status"].tolist() == ["ok", "ok", "not reached"] and log["reason"][0] == "kept"


def test_recorded_gap_is_skipped_openly_and_a_new_one_is_not(tmp_path):
    gap = date(2004, 9, 26)
    asked = []

    def fetch(init):
        asked.append(init)
        raise gefs.MissingFile("not there")

    log = ex.download_extra([gap, INIT], tmp_path, fetch)
    assert log["status"].tolist() == ["source gap", "missing"] and "p03" in log["reason"][0] and asked == [INIT]


# ---- features and comparison ----

def test_only_a_recorded_gap_may_leave_the_comparison():
    keys = pd.DataFrame({"init_date": pd.to_datetime(["2004-09-25", "2004-09-26"]), "state": "Kerala", "district": "A"})
    features = keys.assign(**dict.fromkeys(ex.EXTRA_FEATURES, 1.0))
    kept, dropped = ex.join_features(keys, features[:1])
    assert len(kept) == len(dropped) == 1 and dropped["init_date"][0] == pd.Timestamp("2004-09-26") and kept.notna().all().all()
    with pytest.raises(ValueError, match="2004, 9, 25"):
        ex.join_features(keys, features[1:])


def test_neither_may_change_only_where_the_lost_date_was_trained_on():
    rows = pd.DataFrame({"threshold_mm": 64.5, "evaluate": [2006, 2009], "target_label": pd.Timestamp("2006-06-01"), "district": "A", "chance": [0.2, 0.3]})
    splits = [split_for(2006), split_for(2009)]
    assert run_extra.unchanged_where_expected(rows.assign(chance=[0.2, 0.4]), rows, splits)
    assert not run_extra.unchanged_where_expected(rows.assign(chance=[0.25, 0.3]), rows, splits)


def test_feature_is_the_cell_average_then_the_member_average():
    data = dataset(INIT)
    cells = pd.DataFrame({"state": "Kerala", "district": "A", "lat": [10.0, 10.25], "lon": [76.0, 76.0]})
    row = ex.district_features(data, cells).iloc[0]
    want = data["cape_jkg"].sel(lon=76.0).sel(lat=[10.0, 10.25]).values.astype("f8").mean()
    assert row["fc2_cape_jkg"] == pytest.approx(want) and row["init_date"] == pd.Timestamp(INIT)


@pytest.mark.parametrize(("imd_high", "imerg_low", "add"), [(-0.001, -0.002, True), (0.0, -0.002, False), (0.001, -0.002, False), (-0.001, 0.001, False)])
def test_the_rule_is_the_one_written_down(imd_high, imerg_low, add):
    assert run_extra.decide(imd_high, imerg_low) is add


def test_comparison_notices_a_useful_feature_on_the_same_rows():
    table = build(years=range(2000, 2007))[0]
    table = table[table["state"] == "Kerala"].reset_index(drop=True)
    helpful = np.log1p(table["imd_max_mm"]) + np.random.default_rng(0).normal(0, 0.2, len(table))
    table = table.assign(fc2_pwat_mm=helpful, fc2_cape_jkg=0.0, fc2_u850_ms=0.0)
    split, parts = split_for(2006), []
    for name, extra in ((bo.NEITHER, ()), (run_extra.WITH_EXTRA, ex.EXTRA_FEATURES)):
        parts.append(bo.run_trust(table, split, 64.5, bl.LIGHTGBM, "today, 4 leaves, 100 trees", [bo.Version(name)], extra)[0])
    made = bo.put_in_order(pd.concat(parts, ignore_index=True))
    base = pd.concat([bl.run_split(table, split, 64.5, m)[0] for m in (bl.CLIMATOLOGY, bl.CORRECTED)])
    _, changes, _ = run_extra.compare(pd.concat([made, base], ignore_index=True), table, [split], [("all", lambda r: r["evaluate"] > 0)])
    row = changes[(changes["model_a"] == run_extra.WITH_EXTRA) & (changes["threshold_mm"] == 64.5) & (changes["record"] == "IMD")].iloc[0]
    assert row["model_b"] == bo.NEITHER and row["brier_high"] < 0
