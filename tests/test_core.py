from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from kerala_rain import (
    alerts,
    csgd,
    episodes,
    gefs_index,
    metrics,
    splits,
    truth,
    windows,
)


@pytest.mark.parametrize("lead", [1, 2, 3])
def test_buckets_cover_window_exactly_once(lead):
    hours = np.zeros(120)
    for sign, (a, b) in windows.bucket_terms(lead):
        hours[a:b] += sign
        assert (b - a, b % 6) in {(3, 3), (6, 0)}  # only buckets that exist in the files
    s, e = windows.window_hours(lead)
    assert hours[s:e].tolist() == [1] * 24 and hours.sum() == 24


def test_accumulate_matches_hourly_truth():
    rain = np.random.default_rng(0).gamma(0.3, 5, size=(60, 4, 5))
    b = {(a, z): rain[a:z].sum(0) for a, z in windows.needed_buckets(2)}
    np.testing.assert_allclose(windows.accumulate(b, 2), rain[27:51].sum(0))
    b.pop((48, 51))
    with pytest.raises(KeyError):
        windows.accumulate(b, 2)


def test_wrong_bucket_meaning_is_caught():
    b = {k: np.zeros(3) for k in windows.needed_buckets(2)}
    b[(24, 27)] = np.full(3, 10.0)
    with pytest.raises(ValueError):
        windows.accumulate(b, 2)


def test_labels_and_no_future_observations():
    i = date(2018, 8, 14)
    assert windows.target_label(i, 1) == date(2018, 8, 15)
    assert windows.target_label(i, 2) == date(2018, 8, 16)
    assert windows.last_usable_observation(i) == date(2018, 8, 13)


def _idx(last=54):
    lines, off = [], 0
    for n, h in enumerate(range(3, last + 1, 3), 1):
        a = h - (6 if h % 6 == 0 else 3)
        lines.append(f"{n}:{off}:d=2018081400:APCP:surface:{a}-{h} hour acc fcst:ENS=low-res ctl")
        off += 1000 + n
    return "\n".join(lines)


def test_index_selects_right_ranges():
    m = gefs_index.select(gefs_index.parse_idx(_idx()), 2)
    assert {x.bucket for x in m} == windows.needed_buckets(2) and len(m) == 6
    assert m[0].end - m[0].start + 1 == 1009
    assert m[0].header["Range"].startswith("bytes=")
    with pytest.raises(KeyError):
        gefs_index.select(gefs_index.parse_idx(_idx(30)), 2)
    assert "Days%3A1-10/apcp_sfc_2018081400_c00.grib2" in gefs_index.apcp_url(date(2018, 8, 14), "c00")


def test_episodes():
    e = episodes.label_episodes(["2018-08-09", "2018-08-08", "2018-08-11", "2018-08-15", "2018-08-15"])
    assert e.tolist() == [0, 0, 0, 1]
    assert len(episodes.label_episodes([])) == 0


def test_splits_never_look_ahead():
    for s in splits.development_splits() + splits.test_splits(unlocked=True):
        assert max(s.train) < min(s.calibrate) and max(s.calibrate) < s.evaluate
    assert max(s.evaluate for s in splits.development_splits()) == 2009
    with pytest.raises(PermissionError):
        splits.test_splits()


def test_threshold_needs_enough_episodes():
    assert alerts.min_episodes(0.10) == 9
    assert alerts.choose_threshold(np.linspace(.2, .9, 8), range(8), .1) == alerts.ALWAYS_ALERT
    assert alerts.choose_threshold(np.linspace(.2, .9, 9), range(9), .1) == pytest.approx(.2)


def test_threshold_controls_average_miss_rate():
    rng, missed = np.random.default_rng(1), []
    for _ in range(1500):
        lvl = rng.beta(3, 2, size=41)
        s = np.clip(np.repeat(lvl, 3) + rng.normal(0, .1, 123), 0, 1)
        g = np.repeat(np.arange(41), 3)
        t = alerts.choose_threshold(s[:120], g[:120], .10)
        missed.append((s[120:] < t).mean())
    assert .05 < np.mean(missed) < .11


def test_metrics():
    y = [1, 0, 0, 1]
    assert metrics.brier_skill(y, y, [.5] * 4) == 1
    r = metrics.alert_scores([1, 1, 0, 0], y)
    assert (r["hits"], r["misses"], r["false_alarms"], r["miss_rate"]) == (1, 1, 1, .5)
    assert sum(b["count"] for b in metrics.reliability([0, .05, .5, 1], y)) == 4


def test_cell_table():
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box

    from kerala_rain.districts import cell_table
    g = gpd.GeoDataFrame({"ST_NM": ["S"], "DISTRICT": ["A"]}, geometry=[box(75.875, 10.875, 76.375, 11.175)], crs=4326)
    t = cell_table(g, list(np.arange(8, 13.01, .25)), list(np.arange(74, 78.01, .25)))
    assert set(zip(t.lat, t.lon)) == {(11.0, 76.0), (11.0, 76.25)}
    assert isinstance(t, pd.DataFrame) and t.fraction.min() == pytest.approx(1)


def test_imerg_window_and_lagged_sources():
    a, b = windows.imerg_window(date(2018, 8, 16))
    assert (a.day, a.hour, b.day, b.hour) == (15, 3, 16, 3) and b - a == timedelta(hours=24)
    src = windows.lagged_sources(date(2018, 8, 16))
    assert src == [(date(2018, 8, 14), 2), (date(2018, 8, 13), 3)]
    assert all(windows.target_label(i, k) == date(2018, 8, 16) for i, k in src)


def test_truth_matching_removes_bias_but_not_disagreement():
    rain = np.random.default_rng(3).gamma(.5, 40, 2000)
    t = truth.matched_threshold(rain, rain * .6, 115.6)
    assert truth.agreement(rain >= 115.6, rain * .6 >= t)["overlap"] == 1
    other = np.random.default_rng(4).permutation(rain)
    assert truth.agreement(rain >= 115.6, other >= 115.6)["overlap"] < .3
    assert np.isnan(truth.matched_threshold([1, 2], [1, 2], 115.6))


def test_soft_labels():
    assert truth.soft_label([1, 1, 0], [1, 0, 1], .25).tolist() == [1, .75, .25]
    with pytest.raises(ValueError):
        truth.soft_label([1], [1], .8)


def test_relative_value():
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0], bool)
    assert metrics.relative_value(y, y, .3) == pytest.approx(1)
    assert metrics.relative_value(np.zeros(10), y, .3) == pytest.approx(0)
    assert metrics.relative_value(np.ones(10), y, .05) == pytest.approx(0)
    assert metrics.relative_value(~y, y, .3) < 0


def test_weighted_threshold():
    s, g = np.linspace(.1, .9, 30), np.arange(30)
    same = alerts.choose_threshold(s, g, .1)
    assert alerts.choose_threshold(s, g, .1, {k: 1 for k in g}) == same
    assert alerts.choose_threshold(s, g, .1, {k: .2 for k in g}) == alerts.ALWAYS_ALERT
    with pytest.raises(ValueError):
        alerts.choose_threshold(s, g, .1, {k: 2 for k in g})


def test_csgd_recovers_known_chances():
    rng = np.random.default_rng(5)
    m, z = rng.gamma(2, 12, 6000), rng.gamma(2, 3, 6000)
    known = csgd.SimplifiedCSGD()
    known.q = np.log([2.0, 1.1, 6.0, 2.5, 2.0])
    k, th, s = known._shape(m, z)
    rain = np.maximum(rng.gamma(k, th) - s, 0)
    fit = csgd.SimplifiedCSGD().fit(m, z, rain)
    assert abs(fit.chance(m, z, 64.5) - known.chance(m, z, 64.5)).mean() < .01
    assert (fit.chance(m, z, 115.6) <= fit.chance(m, z, 64.5)).all()


def test_hidden_bucket_error_is_caught():
    b = {k: np.full(3, 20.0) for k in windows.needed_buckets(2)}
    b[(24, 30)], b[(24, 27)] = np.full(3, 2.0), np.full(3, 10.0)
    with pytest.raises(ValueError):
        windows.accumulate(b, 2)


def test_duplicate_buckets_are_refused():
    m = gefs_index.parse_idx(_idx())
    with pytest.raises(ValueError):
        gefs_index.select(m + m, 2)


def test_missing_values_are_never_scored():
    nan = float("nan")
    for f in (metrics.brier, metrics.alert_scores, metrics.reliability, truth.agreement):
        with pytest.raises(ValueError):
            f([1, 0], [1, nan])
        with pytest.raises(ValueError):
            f([1, nan], [1, 0])


def test_same_name_in_another_state_is_ignored():
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box

    from kerala_rain import config
    from kerala_rain.districts import study_districts
    pairs = [("Kerala", d) for d in config.KERALA] + [(s, d) for s, ds in config.HELPERS.items() for d in ds]
    rows = [*pairs, ("Chhattisgarh", "Raigarh")]
    g = gpd.GeoDataFrame(rows, columns=["ST_NM", "DISTRICT"], geometry=[box(0, 0, 1, 1)] * len(rows))
    out = study_districts(g)
    assert len(out) == 33 and "Chhattisgarh" not in set(out.ST_NM)
    with pytest.raises(ValueError):
        study_districts(g.iloc[1:])


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
@pytest.mark.parametrize("which", ["mean", "spread", "rain", "weight"])
def test_csgd_refuses_missing_or_infinite_input(which, bad):
    data = {k: np.full(20, 5.0) for k in ("mean", "spread", "rain", "weight")}
    data[which][3] = bad
    with pytest.raises(ValueError, match=which):
        csgd.SimplifiedCSGD().fit(**data)


@pytest.mark.parametrize("which", ["spread", "rain", "weight"])
def test_csgd_refuses_unequal_lengths(which):
    data = {k: np.full(20, 5.0) for k in ("mean", "spread", "rain", "weight")}
    data[which] = data[which][:1]  # length 1 would otherwise be stretched silently
    with pytest.raises(ValueError, match="length"):
        csgd.SimplifiedCSGD().fit(**data)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
@pytest.mark.parametrize("bucket", sorted(windows.needed_buckets(2)))
def test_accumulate_refuses_missing_or_infinite_rain(bucket, bad):
    b = {k: np.full(3, 20.0) for k in windows.needed_buckets(2)}
    b[(24, 27)] = np.full(3, 10.0)
    b[(51, 54)] = np.full(3, np.nan)  # not needed for lead 2, so it must not matter
    assert windows.accumulate(b, 2).tolist() == [90, 90, 90]
    b[bucket] = np.array([1.0, bad, 1.0])
    with pytest.raises(ValueError, match="missing or infinite"):
        windows.accumulate(b, 2)


def test_matched_threshold_refuses_unfair_limits():
    imd = np.array([120, 120, 1, 1, 1, 1, 1, 1.0])
    assert truth.matched_threshold(imd, [9, 8, 7, 0, 0, 0, 0, 0], 115.6) == 8
    # two IMD events but only one wet IMERG day: the limit would be 0 mm, true every day
    assert np.isnan(truth.matched_threshold(imd, [9, 0, 0, 0, 0, 0, 0, 0], 115.6))
    # ties: 3 IMERG events for 2 IMD events is exactly 1.5 times and allowed, 4 is not
    assert truth.matched_threshold(imd, [9, 8, 8, 0, 0, 0, 0, 0], 115.6) == 8
    assert np.isnan(truth.matched_threshold(imd, [9, 8, 8, 8, 0, 0, 0, 0], 115.6))
