"""Phase 6 tests. All rain here is synthetic."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from test_baselines import spoil
from test_model_table import build

from kerala_rain import baselines as bl
from kerala_rain import borrowing as bo
from kerala_rain import split_features as sf
from kerala_rain.splits import split_for

SPLIT = split_for(2006)
SETTING = {bl.FULL_LOGISTIC: "today, penalty 10", bl.LIGHTGBM: "today, 4 leaves, 100 trees"}


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    """Two Kerala districts and one in Goa, 2000-2006."""
    made = build(years=range(2000, 2007))[0]
    made["fc2_mean_mm"] = 0.4 * made["imd_max_mm"] + np.random.default_rng(3).gamma(2, 8, len(made))
    return made


def run(table, kind=bl.FULL_LOGISTIC, trust=0.0, versions=None):
    versions = versions or [v for v in bo.VERSIONS if v.trust == trust]
    return bo.run_trust(table, SPLIT, 64.5, kind, SETTING[kind], versions)


# ---- labels ----

def test_labels_are_soft_only_when_the_records_disagree(table):
    label, _ = bo.training_labels(table, SPLIT, 64.5, 0.25)
    rows = sf.training_rows(table, SPLIT)
    limit = sf.imerg_limits(table, SPLIT, 64.5).set_index("district")["imerg_limit_mm"]
    imd, imerg = rows["imd_max_mm"] >= 64.5, rows["imerg_max_mm"] >= rows["district"].map(limit)
    for a, b, want in ((1, 1, 1), (1, 0, 0.75), (0, 1, 0.25), (0, 0, 0)):
        here = ((imd == a) & (imerg == b)).to_numpy()
        assert here.any() and np.allclose(label[here], want)


def test_no_fair_imerg_limit_means_imd_alone_and_is_named(table):
    dry = table.copy()
    dry.loc[dry["district"] == "B", "imerg_max_mm"] = 0.0
    label, named = bo.training_labels(dry, SPLIT, 64.5, 0.5)
    here = (sf.training_rows(dry, SPLIT)["district"] == "B").to_numpy()
    assert named == ["B"] and set(label[here]) == {0.0, 1.0}


def test_two_copies_give_the_same_loss_as_the_soft_label():
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=300)})
    label, weight, p = rng.choice([0, 0.25, 0.75, 1], 300), rng.random(300), rng.uniform(0.01, 0.99, 300)
    soft = -(weight * (label * np.log(p) + (1 - label) * np.log(1 - p))).sum()
    copies, y, w = bo.two_copies(x.assign(p=p), label, weight)
    q = copies["p"].to_numpy()
    assert -(w * np.where(y == 1, np.log(q), np.log(1 - q))).sum() == pytest.approx(soft)
    assert w.sum() == pytest.approx(weight.sum())


def test_two_copies_fit_reaches_the_minimum_of_the_soft_loss():
    rng = np.random.default_rng(1)
    x = pd.DataFrame({"a": rng.normal(size=400)})
    label, weight = rng.choice([0, 0.25, 0.75, 1], 400), rng.random(400)
    copies, y, w = bo.two_copies(x, label, weight)
    fit = LogisticRegression(alpha=0, tol=1e-9, max_iter=1000).fit(copies, y, sample_weight=w)
    gap = weight * (fit.predict_proba(x)[:, 1] - label)
    assert abs(gap.sum()) < 1e-4 and abs((gap * x["a"]).sum()) < 1e-4  # slope of the soft loss is zero there


# ---- weights ----

def test_kerala_weighs_1_a_twin_weighs_1_and_a_stranger_almost_0(table):
    twin = table[table["district"] == "A"].assign(state="Goa", district="Twin")
    far = table[table["district"] == "A"].assign(state="Goa", district="Far", elev_mean_m=9000.0, relief_m=9000.0, coast_km=900.0)
    both = pd.concat([table, twin, far], ignore_index=True)
    w = sf.similarity_weights(both, SPLIT, 0.5)["weight"].droplevel("state")
    assert w["A"] == w["B"] == 1 and w["Twin"] == pytest.approx(1) and w["Far"] < 0.001
    row_weight = bo.training_weights(both, SPLIT, 0.5)
    assert (row_weight[(sf.training_rows(both, SPLIT)["state"] == "Kerala").to_numpy()] == 1).all()


def test_very_large_tau_is_equal_weight_and_tau_0_is_refused(table):
    assert (bo.training_weights(table, SPLIT, np.inf) == 1).all()
    with pytest.raises(ValueError, match="tau"):
        bo.training_weights(table, SPLIT, 0)


def test_weights_and_labels_ignore_later_years(table):
    later = spoil(table, range(2003, 2007))
    np.testing.assert_array_equal(bo.training_weights(table, SPLIT, 1), bo.training_weights(later, SPLIT, 1))
    np.testing.assert_array_equal(bo.training_labels(table, SPLIT, 64.5, 0.5)[0], bo.training_labels(later, SPLIT, 64.5, 0.5)[0])
    assert not np.array_equal(bo.training_weights(table, SPLIT, 1), bo.training_weights(spoil(table, [2000]), SPLIT, 1))


# ---- whole versions ----

@pytest.mark.parametrize("kind", bo.KINDS)
def test_neither_gives_back_the_phase_5_model(table, kind):
    kerala = table[table["state"] == "Kerala"]
    old = {bl.FULL_LOGISTIC: bl.FullLogistic, bl.LIGHTGBM: bl.LightGBMForecast}[kind]
    want = bl.Calibrated(64.5, {"only": lambda: old(64.5, SETTING[kind])}).fit(sf.training_rows(kerala, SPLIT))
    made = run(table, kind, versions=[bo.VERSIONS[0]])[0]
    np.testing.assert_allclose(made["chance"], want.predict(kerala[kerala["year"] >= 2003]), atol=1e-6)


@pytest.mark.parametrize("kind", bo.KINDS)
@pytest.mark.parametrize("trust", [0.0, 0.5])
def test_later_years_never_change_a_prediction(table, kind, trust):
    before, after = run(table, kind, trust), run(spoil(table, range(2003, 2007)), kind, trust)
    pd.testing.assert_frame_equal(before[0], after[0])
    pd.testing.assert_frame_equal(before[1], after[1])


def test_the_held_out_year_does_not_shape_its_own_prediction(table):
    how = (64.5, bl.FULL_LOGISTIC, SETTING[bl.FULL_LOGISTIC], 0.5, 1.0)
    first = (sf.training_rows(table[table["state"] == "Kerala"], SPLIT)["year"] == 2000).to_numpy()
    before, after = (bo.held_out_chances(t, SPLIT, *how) for t in (table, spoil(table, [2000])))
    np.testing.assert_array_equal(before[first], after[first])
    assert not np.allclose(before[~first], after[~first])


def test_a_harmful_helper_is_refused_by_the_pretest_but_not_by_the_equal_reference(table):
    bad, goa = table.copy(), table["state"] == "Goa"
    bad.loc[goa, "imd_event_64"] = 1 - bad.loc[goa, "imd_event_64"]
    twin = bad[goa].assign(**{c: bad.loc[bad["district"] == "A", c].iloc[0] for c in ("elev_mean_m", "relief_m", "coast_km")})
    bad = pd.concat([bad[~goa], twin], ignore_index=True)
    made, log = run(bad)
    log, chance = log.set_index("model"), {m: g["chance"].to_numpy() for m, g in made.groupby("model")}
    assert not log.loc["B tau 2", "borrowed"] and log.loc[bo.EQUAL, "borrowed"]
    np.testing.assert_array_equal(chance["B tau 2"], chance[bo.NEITHER])
    assert not np.allclose(chance[bo.EQUAL], chance[bo.NEITHER])


def test_locked_years_are_refused(table):
    with pytest.raises(PermissionError):
        bo.run_trust(table, split_for(2010), 64.5, bl.LIGHTGBM, SETTING[bl.LIGHTGBM], bo.VERSIONS[:1])


def test_every_planned_version_is_there():
    assert len(bo.VERSIONS) == 13 and len({v.name for v in bo.VERSIONS}) == 13
    assert {(v.trust, v.tau) for v in bo.VERSIONS} == {(t, tau) for t in (0, .25, .5) for tau in (None, .5, 1, 2)} | {(0, np.inf)}


def test_order_lowers_only_the_higher_limit():
    base = pd.DataFrame({"kind": "k", "model": "m", "evaluate": 2006, "target_label": pd.Timestamp("2006-06-01"), "state": "Kerala", "district": ["A", "B"]})
    made = pd.concat([base.assign(threshold_mm=115.6, chance=[0.4, 0.1]), base.assign(threshold_mm=64.5, chance=[0.3, 0.2])], ignore_index=True)
    out = bo.put_in_order(made)
    assert out["chance"].tolist() == [0.3, 0.1, 0.3, 0.2] and out["chance_before_order"].tolist() == [0.4, 0.1, 0.3, 0.2]
    with pytest.raises(ValueError, match="missing"):
        bo.put_in_order(made.iloc[:3])


def test_split_with_overlapping_years_is_refused(table):
    with pytest.raises(ValueError, match="overlap"):
        bo.training_weights(table, replace(SPLIT, train=(2000, 2001, 2006)), 1)
