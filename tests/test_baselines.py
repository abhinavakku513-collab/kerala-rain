"""Phase 5 tests. All rain here is synthetic."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import gamma
from sklearn.metrics import average_precision_score
from test_model_table import build

from kerala_rain import baselines as bl
from kerala_rain import scoring as sc
from kerala_rain import split_features as sf
from kerala_rain.csgd import SimplifiedCSGD, log_likelihood
from kerala_rain.model_table import TARGETS
from kerala_rain.splits import Split, split_for

SPLIT = split_for(2006)


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    """Two Kerala districts, 2000-2006, where a wetter forecast really does mean more rain."""
    made = build(years=range(2000, 2007))[0]
    made = made[made["state"] == "Kerala"].reset_index(drop=True)
    made["fc2_mean_mm"] = 0.4 * made["imd_max_mm"] + np.random.default_rng(3).gamma(2, 8, len(made))
    return made


def spoil(table: pd.DataFrame, years) -> pd.DataFrame:
    """Turn the observed rain of some years upside down."""
    out, where = table.copy(), table["year"].isin(years)
    out.loc[where, ["imd_max_mm", "imerg_max_mm"]] = 300 - out.loc[where, ["imd_max_mm", "imerg_max_mm"]].clip(upper=300)
    for tag, limit in (("64", 64.5), ("115", 115.6), ("204", 204.5)):
        out[f"imd_event_{tag}"] = (out["imd_max_mm"] >= limit).astype("int8")
    return out


# ---- models ----

def test_all_five_share_one_interface_and_the_same_rows(table):
    rows = [bl.run_split(table, SPLIT, 64.5, name)[0] for name in (*bl.MODELS, bl.FULL_LOGISTIC)]
    for r in rows:
        assert r["chance"].between(0, 1).all() and r[["target_label", "district"]].equals(rows[0][["target_label", "district"]])
        assert set(r.loc[r["role"] == "evaluate", "year"]) == {2006} and set(r.loc[r["role"] == "calibrate", "year"]) == {2003, 2004, 2005}


@pytest.mark.parametrize("name", (*bl.MODELS, bl.FULL_LOGISTIC))
def test_later_years_never_change_a_prediction_but_training_years_do(table, name):
    before = bl.run_split(table, SPLIT, 64.5, name)[0]["chance"]
    pd.testing.assert_series_equal(before, bl.run_split(spoil(table, range(2003, 2007)), SPLIT, 64.5, name)[0]["chance"])
    if name != bl.RAW:  # the raw forecast learns nothing
        assert not np.allclose(before, bl.run_split(spoil(table, [2000]), SPLIT, 64.5, name)[0]["chance"])


def test_climatology_matches_the_split_safe_version(table):
    model = bl.Climatology(64.5).fit(sf.training_rows(table, SPLIT))
    row = table[table["year"] == 2006].iloc[[50]]
    want = sf.climatology(table, SPLIT, 64.5).loc[("Kerala", row["district"].iloc[0]), row["season_day"].iloc[0]]
    assert model.predict(row)[0] == want


def test_held_out_predictions_never_see_their_own_year(table):
    seen = []

    class Spy(bl.RawForecast):
        def fit(self, train):
            self.years = set(train["year"])
            return self

        def predict(self, rows):
            seen.append((self.years, set(rows["year"])))
            return super().predict(rows)

    bl.held_out(lambda: Spy(64.5), table[table["year"] <= 2002])
    assert seen == [({2001, 2002}, {2000}), ({2000, 2002}, {2001}), ({2000, 2001}, {2002})]


def test_calibration_repairs_chances_that_are_twice_too_low(table):
    class Shy(bl.CorrectedForecast):
        def predict(self, rows):
            return super().predict(rows) / 2

    train = table[table["year"] <= 2005]
    model = bl.Calibrated(64.5, {"shy": lambda: Shy(64.5)}).fit(train)
    rate = train["imd_event_64"].mean()
    assert model.uncalibrated(train).mean() < 0.6 * rate and model.predict(train).mean() == pytest.approx(rate, rel=0.15)


def test_too_few_events_falls_back_to_climatology_and_says_so(table):
    dry = table.copy()
    dry.loc[dry["year"] <= 2002, "imd_event_115"] = 0
    dry.loc[dry.index[:3], "imd_event_115"] = 1
    made, log, _ = bl.run_split(dry, SPLIT, 115.6, bl.CORRECTED)
    assert log["fallback"].startswith("climatology used: 3 events in 1 episodes")
    np.testing.assert_array_equal(made["chance"], bl.run_split(dry, SPLIT, 115.6, bl.CLIMATOLOGY)[0]["chance"])
    assert bl.run_split(table, SPLIT, 64.5, bl.CORRECTED)[1]["fallback"] == ""


def test_locked_years_are_refused(table):
    with pytest.raises(PermissionError):
        bl.run_split(table, split_for(2010), 64.5, bl.CLIMATOLOGY)


def test_no_model_uses_a_target_and_there_are_at_most_12_settings():
    used = {*bl.ENSEMBLE, *(c for columns in bl.LGBM_FEATURES.values() for c in columns)}
    assert not used & set(TARGETS) and not [c for c in used if c.startswith(("imd", "imerg"))]
    assert len(bl.LGBM_SETTINGS) <= 12


def test_full_logistic_gets_exactly_the_inputs_of_lightgbm():
    assert {tuple(bl.FullLogistic(64.5, s).columns) for s in bl.LOGISTIC_SETTINGS} == set(bl.LGBM_FEATURES.values())
    assert {bl.FullLogistic(64.5, s).penalty for s in bl.LOGISTIC_SETTINGS} == {1, 10, 100, 1000}
    assert bl.CorrectedForecast(64.5).penalty == bl.WEAK_PENALTY and len(bl.LOGISTIC_SETTINGS) <= 12


def test_a_stronger_penalty_shrinks_the_full_logistic(table):
    train = table[table["year"] <= 2002]
    sizes = [np.abs(bl.FullLogistic(64.5, f"today, penalty {p}").fit(train).model[-1].coef_).sum() for p in (1, 1000)]
    assert sizes[1] < sizes[0]


def test_only_models_with_a_feature_list_accept_the_canary():
    with pytest.raises(ValueError, match="no extra features"):
        bl.make_model(bl.CSGD, 64.5, ("canary",))


# ---- CSGD ----

def test_csgd_likelihood_equals_scipy():
    rng = np.random.default_rng(0)
    rain, k, th = rng.gamma(0.5, 20, 300), rng.uniform(0.2, 9, 300), rng.uniform(1, 30, 300)
    rain[:50] = 0
    dry = rain < 0.1
    want = np.where(dry, gamma.logcdf(0.1 + 0.7, k, scale=th), gamma.logpdf(rain + 0.7, k, scale=th))
    np.testing.assert_allclose(log_likelihood(rain, dry, k, th, 0.7), want, rtol=1e-9)


def test_csgd_gives_a_chance_when_every_member_forecasts_zero():
    model = SimplifiedCSGD()
    model.q = np.array([0.4, 0.2, -466.0, 1.4, -0.4])  # base spread shrunk to nothing, as one real split did
    assert model.chance([0.0], [0.0], 64.5)[0] == 0


# ---- scoring ----

def make_rows(seed=0, days=120, models=("a", "b")) -> pd.DataFrame:
    rng, parts = np.random.default_rng(seed), []
    dates = pd.date_range("2006-06-01", periods=days)
    truth = rng.random((days, 2)) < 0.2
    for m in models:
        for k, district in enumerate(("A", "B")):
            parts.append(pd.DataFrame({"target_label": dates, "state": "Kerala", "district": district, "model": m, "threshold_mm": 64.5,
                                       "evaluate": 2006, "role": "evaluate", "imd": truth[:, k].astype(float),
                                       "imerg": rng.permutation(truth[:, k]).astype(float), "chance": rng.random(days).round(1)}))
    out = pd.concat(parts, ignore_index=True)
    out["imerg"] = out.groupby(["target_label", "district"])["imerg"].transform("first")
    return out.assign(alert=out["chance"] >= 0.5)


def test_average_precision_equals_sklearn_with_ties_and_weights():
    rng = np.random.default_rng(1)
    p, y, week = rng.random(400).round(1), (rng.random(400) < 0.2).astype(float), np.repeat(np.arange(20), 20)
    draws = np.vstack([np.ones((1, 20), int), sc.week_draws(20, 5)])
    want = [average_precision_score(y, p, sample_weight=d[week]) for d in draws]
    np.testing.assert_allclose(sc.average_precision(p, y, week, draws), want)


def test_weeks_stay_whole_and_differ_between_years():
    week = sc.week_numbers(pd.Series(pd.to_datetime(["2006-06-05", "2006-06-11", "2006-06-12", "2007-06-04"])))
    assert week.tolist() == [0, 0, 1, 2]
    assert (sc.week_draws(7, 50).sum(axis=1) == 7).all() and (sc.week_draws(7, 50) == sc.week_draws(7, 50)).all()


def test_scores_match_simple_sums_and_a_model_never_beats_itself():
    rows = make_rows()
    rows.loc[rows["model"] == "b", ["chance", "alert"]] = rows.loc[rows["model"] == "a", ["chance", "alert"]].to_numpy()
    rows = rows.astype({"chance": float, "alert": bool})
    scores, pairs = sc.score_all(rows, [("all", lambda r: r["evaluate"] > 0)], ("a", "b"))
    one, a = scores[scores["record"] == "IMD"].iloc[0], rows[rows["model"] == "a"]
    assert one["brier"] == pytest.approx(((a["chance"] - a["imd"]) ** 2).mean())
    assert one["miss_rate"] == pytest.approx((~a.loc[a["imd"] == 1, "alert"]).mean())
    assert one["events"] == a["imd"].sum() and one["alerts_per_district_season"] == a["alert"].sum() / 2
    assert (pairs["brier_verdict"] == "no clear difference").all()


def test_scoring_refuses_calibration_years_and_unequal_rows():
    rows, scope = make_rows(), [("all", lambda r: r["evaluate"] > 0)]
    with pytest.raises(ValueError, match="calibration years"):
        sc.score_all(rows.assign(role="calibrate"), scope, ("a", "b"))
    with pytest.raises(ValueError, match="same rows"):
        sc.score_all(rows.drop(index=3), scope, ("a", "b"))


def test_district_without_a_fair_imerg_limit_leaves_only_the_imerg_view():
    rows = make_rows()
    rows.loc[rows["district"] == "B", "imerg"] = np.nan
    sizes = {name: len(view) for name, _, view in sc.record_views(rows)}
    assert sizes == {"IMD": 480, "IMD, same rows as IMERG": 240, "IMERG": 240}


def test_alert_level_uses_calibration_years_only():
    old = pd.concat([make_rows(s, 90).assign(role="calibrate", target_label=lambda r, s=s: r["target_label"] - pd.DateOffset(years=s))
                     for s in (1, 2, 3)])
    now = make_rows(9)
    first = sc.add_alerts(pd.concat([old, now], ignore_index=True))[1]
    second = sc.add_alerts(pd.concat([old, now.assign(imd=1 - now["imd"], chance=0.0)], ignore_index=True))[1]
    pd.testing.assert_frame_equal(first, second)


def test_imerg_events_use_training_year_limits(table):
    made = bl.run_split(table, SPLIT, 64.5, bl.RAW)[0]
    first = sc.add_events(made, table, [SPLIT])["imerg_limit_mm"]
    pd.testing.assert_series_equal(first, sc.add_events(made, spoil(table, range(2003, 2007)), [SPLIT])["imerg_limit_mm"])
    with pytest.raises(ValueError, match="overlap"):
        sc.add_events(made, table, [Split((2000, 2001, 2006), (2003, 2004, 2005), 2006)])
