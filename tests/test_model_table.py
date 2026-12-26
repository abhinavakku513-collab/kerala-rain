"""Phase 4 tests. All rain and terrain here is synthetic."""
from datetime import date

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from get_etopo import read_dods, request_url
from shapely.geometry import box

from kerala_rain import model_table as mt
from kerala_rain import split_features as sf
from kerala_rain.extra_fields import EXTRA_FEATURES
from kerala_rain.gefs import LATS, LONS
from kerala_rain.gefs_index import MEMBERS
from kerala_rain.observations import ROOT
from kerala_rain.splits import Split, development_splits, split_for
from kerala_rain.terrain import ETOPO_BOX, POINTS_PER_DEGREE, open_sea, terrain_table

PLACES = [("Kerala", "A", 10.0, 76.0), ("Kerala", "B", 11.0, 76.0), ("Goa", "C", 15.0, 74.0)]
CELLS = pd.DataFrame([(s, d, la + k / 4, lo) for s, d, la, lo in PLACES for k in (0, 1)],
                     columns=["state", "district", "lat", "lon"])
TERRAIN = pd.DataFrame({"state": ["Kerala", "Kerala", "Goa"], "district": ["A", "B", "C"], "elev_mean_m": [5.0, 900.0, 80.0],
                        "relief_m": [10.0, 1400.0, 180.0], "coast_km": [9.0, 80.0, 20.0]})


def forecast(year=2001, missing=(), seed=0) -> xr.Dataset:
    labels = pd.date_range(f"{year}-06-01", f"{year}-09-30")
    rain = np.random.default_rng(seed).gamma(0.5, 20, (2, len(labels), 5, len(LATS), len(LONS))).round(1).astype("f4")
    for lead, day in missing:
        rain[lead - 2, labels.get_loc(pd.Timestamp(day))] = np.nan
    inits = np.array([labels - pd.Timedelta(days=lead) for lead in (2, 3)])
    return xr.Dataset({"rain_mm": (("lead", "target_label", "member", "lat", "lon"), rain)},
                      coords={"lead": [2, 3], "target_label": labels, "member": list(MEMBERS), "lat": LATS, "lon": LONS,
                              "init_date": (("lead", "target_label"), inits)})


def daily(years=(2001,), seed=1) -> pd.DataFrame:
    rng, parts = np.random.default_rng(seed), []
    for year in years:
        dates = pd.date_range(f"{year}-01-01", f"{year}-12-31")
        for state, district, *_ in PLACES:
            low = rng.gamma(0.5, 20, len(dates))
            parts.append(pd.DataFrame({"state": state, "district": district, "imd_label": dates, "rain_max_mm": low * 1.5,
                                       "rain_mean_mm": low, "imerg_max_mm": low * rng.uniform(0.5, 1.2, len(dates))}))
    return pd.concat(parts, ignore_index=True)


def build(observed=None, years=(2001,), missing=()):
    observed = daily(years) if observed is None else observed
    return mt.build_table([forecast(y, missing, y) for y in years], observed, CELLS, TERRAIN)


def one(table, district, label):
    return table[(table["district"] == district) & (table["target_label"] == label)].iloc[0]


# ---- shape, dates and gaps ----

def test_one_row_per_start_and_district_with_the_right_dates():
    table, dropped = build()
    assert len(table) == 122 * 3 and dropped.empty and tuple(table.columns) == mt.COLUMNS
    assert not table.duplicated(["init_date", "state", "district"]).any() and not table.isna().any().any()
    assert (table["target_label"] - table["init_date"]).eq(pd.Timedelta(days=2)).all()
    assert (table["season_day"].min(), table["season_day"].max()) == (1, 122)


def test_missing_main_forecast_drops_the_rows_and_missing_lag_stays_empty():
    table, dropped = build(missing=[(2, "2001-07-10"), (3, "2001-07-11")])
    assert len(table) == 121 * 3 and set(dropped["target_label"]) == {pd.Timestamp("2001-07-10")} and len(dropped) == 3
    row = one(table, "A", "2001-07-11")
    assert row[list(mt.FEATURES["previous_day_forecast"])].isna().all()  # counts too: never 0
    assert row[list(mt.FEATURES["forecast"])].notna().all()
    assert table.drop(columns=list(mt.FEATURES["previous_day_forecast"])).notna().all().all()


def test_missing_observed_rain_is_refused():
    observed = daily()
    observed.loc[observed["imd_label"] == "2001-08-01", "rain_max_mm"] = np.nan
    with pytest.raises(ValueError, match="missing observed rain"):
        build(observed)
    whole = daily()
    with pytest.raises(ValueError, match="out of order"):
        build(whole[whole["imd_label"] != pd.Timestamp("2001-06-20")])


# ---- no future information ----

def test_features_ignore_rain_from_the_start_date_onwards():
    """Change every observed value from label init onwards: no feature of that row may move."""
    observed, label = daily(), pd.Timestamp("2001-07-10")
    init = label - pd.Timedelta(days=2)
    features = [c for group in mt.FEATURES.values() for c in group]
    before = one(build(observed)[0], "A", label)[features]
    later, earlier = observed.copy(), observed.copy()
    later.loc[later["imd_label"] >= init, ["rain_max_mm", "rain_mean_mm", "imerg_max_mm"]] += 500
    earlier.loc[earlier["imd_label"] == init - pd.Timedelta(days=1), "rain_mean_mm"] += 500
    pd.testing.assert_series_equal(before, one(build(later)[0], "A", label)[features])
    changed = one(build(earlier)[0], "A", label)[features]  # the last allowed day must matter
    assert changed["obs_3day_mm"] == pytest.approx(before["obs_3day_mm"] + 500)


def test_observed_sums_by_hand():
    dates = pd.date_range("2001-05-01", periods=30)
    out = mt.observed_features(pd.Series(np.arange(30.0), dates), pd.DatetimeIndex(["2001-05-11"]))  # last label 10 May = 9
    assert out["obs_3day_mm"].tolist() == [7 + 8 + 9] and out["obs_7day_mm"].tolist() == [sum(range(3, 10))]
    with pytest.raises(ValueError, match="not enough"):
        mt.observed_features(pd.Series(np.arange(30.0), dates), pd.DatetimeIndex(["2001-05-04"]))


def test_no_trained_value_or_target_is_a_feature():
    features = {c for group in mt.FEATURES.values() for c in group}
    assert not features & {*mt.TARGETS, *mt.KEYS}
    assert not [c for c in mt.COLUMNS if any(w in c for w in ("clim", "scaled", "weight", "imerg_event", "p95"))]


def test_dictionary_lists_exactly_the_columns():
    text = (ROOT / "docs" / "DATA_DICTIONARY.md").read_text(encoding="utf-8")
    listed = [name.strip("`") for line in text.splitlines() if line.startswith("| `") for name in line.split("|")[1].split()]
    assert sorted(listed) == sorted([*mt.COLUMNS, *EXTRA_FEATURES])  # the last three live in extra_features.parquet


# ---- forecast features ----

def test_masks_cover_the_right_cells():
    masks = mt.district_masks(CELLS[CELLS["district"] == "A"], LATS, LONS)
    upwind = {(float(LATS[i]), float(LONS[j])) for i, j in np.argwhere(masks["upwind"])}
    assert upwind == {(la, lo) for la in (10.0, 10.25) for lo in (75.0, 75.25, 75.5, 75.75)}
    near = {(float(LATS[i]), float(LONS[j])) for i, j in np.argwhere(masks["nearby"])}
    assert (10.0, 76.0) in near and (9.5, 76.0) in near and (10.25, 76.5) in near
    assert (9.5, 76.25) not in near and (9.25, 76.0) not in near


@pytest.mark.parametrize(("lat", "lon"), [(7.25, 76.0), (10.0, 71.5), (10.1, 76.0), (30.0, 76.0)])
def test_area_leaving_the_box_is_refused(lat, lon):
    with pytest.raises(ValueError, match="forecast box"):
        mt.district_masks(pd.DataFrame({"lat": [lat], "lon": [lon]}), LATS, LONS)


def test_forecast_features_by_hand():
    rain = np.zeros((1, 5, 1, 4), "f4")
    rain[0, :, 0, 1] = [10, 20, 115.6, 64.5, 204.5]  # inside; 115.6 in 32 bits is just below 115.6
    rain[0, 0, 0, 2] = 30                            # inside: the member's highest cell counts
    rain[0, 1, 0, 3], rain[0, :, 0, 0] = 300, 8      # nearby only; upwind
    pick = {"inside": [1, 2], "nearby": [1, 2, 3], "upwind": [0]}
    masks = {k: np.isin(np.arange(4), v)[None] for k, v in pick.items()}
    out = {k: float(v[0]) for k, v in mt.forecast_features(rain, masks).items()}
    values = [30, 20, 115.6, 64.5, 204.5]
    assert out == pytest.approx({
        "mean_mm": np.mean(values), "max_mm": 204.5, "min_mm": 20, "spread_mm": np.std(values, ddof=1), "members_64": 3,
        "members_115": 2, "members_204": 1, "upwind_mm": 8, "nearby_mean_mm": (30 + 300 + 115.6 + 64.5 + 204.5) / 5, "nearby_max_mm": 300})


# ---- terrain ----

def test_terrain_uses_land_points_only():
    lat, lon = np.arange(0.5, 10), np.arange(0.5, 10)
    height = np.tile([-50.0, -50, 0, 10, 20, 30, 40, 50, 60, 70], (10, 1))
    height[5, 6] = -5  # a lake: not sea, not land
    shape = gpd.GeoDataFrame({"ST_NM": ["X"], "DISTRICT": ["Y"]}, geometry=[box(2, 5, 7, 6)])
    row = terrain_table(shape, xr.DataArray(height, dims=("lat", "lon"), coords={"lat": lat, "lon": lon})).iloc[0]
    assert row["elev_mean_m"] == 20 and row["relief_m"] == pytest.approx(16)  # 10, 20, 30
    assert row["coast_km"] == pytest.approx(2 * 111.19 * np.cos(np.radians(5.5)), rel=1e-3)  # 1, 2 and 3 degrees away
    assert not open_sea(height)[5, 6]
    with pytest.raises(ValueError, match="no land"):
        terrain_table(shape, xr.DataArray(height * 0 - 1, dims=("lat", "lon"), coords={"lat": lat, "lon": lon}))


def test_terrain_reply_is_read_and_a_short_one_refused():
    south, north, west, east = ETOPO_BOX
    ny, nx = (north - south) * POINTS_PER_DEGREE, (east - west) * POINTS_PER_DEGREE
    height = np.arange(ny * nx, dtype=">f4")
    body = b"Dataset { Float32 z[lat][lon]; }\nData:\n" + b"".join(
        np.array([len(a)] * 2, ">i4").tobytes() + a.tobytes()
        for a in (height, np.linspace(south, north, ny).astype(">f8"), np.linspace(west, east, nx).astype(">f8")))
    data = read_dods(body)
    assert data["height_m"].shape == (ny, nx) and float(data["height_m"][1, 0]) == nx
    for bad in (body[:-8], body + b"x", b"<html>Error</html>"):
        with pytest.raises(ValueError):
            read_dods(bad)
    assert "%5B5700:1:6659%5D%5B14940:1:15779%5D" in request_url()


# ---- values learned inside a split ----

SPLIT = Split((2000, 2001, 2002), (2003, 2004, 2005), 2006)


@pytest.fixture(scope="module")
def table():
    return build(years=range(2000, 2008))[0]


LEARNED = {
    "climatology": lambda t, s: sf.climatology(t, s, 64.5),
    "rain descriptions": sf.rain_descriptions,
    "scaling": lambda t, s: sf.scaling(t, s, ["fc2_mean_mm", "obs_3day_mm"]),
    "similarity weights": lambda t, s: sf.similarity_weights(t, s, 1.0),
    "IMERG limits": lambda t, s: sf.imerg_limits(t, s, 64.5),
}


@pytest.mark.parametrize("name", LEARNED)
def test_learned_values_come_from_training_years_only(table, name):
    learn = LEARNED[name]
    spoiled = table.copy()
    later = ~spoiled["year"].isin(SPLIT.train)
    spoiled.loc[later, ["imd_max_mm", "imerg_max_mm", "fc2_mean_mm", "obs_3day_mm"]] = 9999.0
    spoiled.loc[later, "imd_event_64"] = 1
    pd.testing.assert_frame_equal(learn(table, SPLIT), learn(spoiled, SPLIT))
    assert not learn(table, SPLIT).equals(learn(table, split_for(2007)))  # one more training year


def test_climatology_by_hand(table):
    got = sf.climatology(table, SPLIT, 64.5)
    rows = table[table["year"].isin(SPLIT.train) & (table["district"] == "B")]
    for day in (1, 60, 122):
        assert got.loc[("Kerala", "B"), day] == pytest.approx(rows[(rows["season_day"] - day).abs() <= 15]["imd_event_64"].mean())


def test_similarity_weights(table):
    out = sf.similarity_weights(table, SPLIT, 1.0)
    assert (out.loc[["Kerala"], "weight"] == 1).all() and 0 < out.loc[("Goa", "C"), "weight"] < 1
    d = out.loc[("Goa", "C"), "distance"]
    assert out.loc[("Goa", "C"), "weight"] == pytest.approx(np.exp(-d * d / 2))
    assert (sf.similarity_weights(table, SPLIT, 2.0)["weight"] >= out["weight"]).all()
    with pytest.raises(ValueError, match="tau"):
        sf.similarity_weights(table, SPLIT, 0)


def test_unfair_imerg_limits_stay_listed(table):
    dry = table.copy()
    dry.loc[dry["district"] == "C", "imd_max_mm"] = 1.0
    out = sf.imerg_limits(dry, SPLIT, 64.5).set_index("district")
    assert len(out) == 3 and np.isnan(out.loc["C", "imerg_limit_mm"]) and out.loc["C", "reason"] == "no IMD event in training"
    assert out.loc["A", "reason"] == "" and out.loc["A", "imerg_events"] == out.loc["A", "imd_events"]


def test_bad_splits_are_refused(table):
    with pytest.raises(ValueError, match="overlap"):
        sf.training_rows(table, Split((2000, 2003), (2003, 2004, 2005), 2006))
    with pytest.raises(ValueError, match="missing from the table"):
        sf.training_rows(table[table["year"] != 2001], SPLIT)
    with pytest.raises(ValueError, match="constant"):
        sf.scaling(table.assign(fc2_mean_mm=1.0), SPLIT, ["fc2_mean_mm"])
    assert all(date(s.evaluate, 1, 1) > date(max(s.train), 12, 31) for s in development_splits())
