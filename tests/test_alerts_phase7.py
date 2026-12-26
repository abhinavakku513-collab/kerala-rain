"""Phase 7 tests. All rain here is synthetic."""
import choose_alerts
import numpy as np
import pandas as pd
import pytest
import recheck_extra
from check_two_week import side_by_side
from test_baselines import make_rows

from kerala_rain import alert_rules as ar
from kerala_rain import scoring as sc
from kerala_rain.alerts import ALWAYS_ALERT
from kerala_rain.metrics import alert_scores


def calibration(episodes=(12, 12, 12), chance=(0.5, 0.5, 0.5)) -> pd.DataFrame:
    """One event every 5 days (each its own episode) in 2003, 2004 and 2005, plus one evaluated day."""
    parts = [pd.DataFrame({"target_label": pd.date_range(f"{y}-06-01", periods=n, freq="5D"), "chance": p, "role": "calibrate", "imd": 1.0})
             for y, n, p in zip((2003, 2004, 2005), episodes, chance, strict=True)]
    now = pd.DataFrame({"target_label": [pd.Timestamp("2006-06-01")], "chance": 0.3, "role": "evaluate", "imd": 1.0})
    return pd.concat([*parts, now], ignore_index=True).assign(threshold_mm=64.5, model="a", evaluate=2006, state="Kerala", district="A")


# ---- blocks ----

def test_two_week_blocks_pair_weeks_inside_each_year():
    days = pd.Series(pd.to_datetime(["2006-06-01", "2006-06-05", "2006-06-12", "2006-06-19", "2006-06-26", "2007-06-01", "2007-06-04"]))
    assert sc.block_numbers(days, 2).tolist() == [0, 0, 1, 1, 2, 3, 3]
    assert sc.block_numbers(days, 2, start=1).tolist() == [0, 1, 1, 2, 2, 3, 4]
    np.testing.assert_array_equal(sc.block_numbers(days, 1), sc.week_numbers(days))


def test_owner_rule_needs_the_whole_interval_below_zero():
    assert recheck_extra.keep(-1e-6) and not recheck_extra.keep(0.0) and not recheck_extra.keep(1e-6)
    assert [name for name, *_, decides in recheck_extra.BLOCKS if decides] == ["2 weeks"]


def test_the_wider_interval_decides():
    base = {"comparison": "c", "threshold_mm": 64.5, "scope": "s", "record": "IMD", "model_a": "a", "model_b": "b", "brier_a_minus_b": -1.0, "ap_a_minus_b": 1.0}
    one = base | {"block_weeks": 1, "brier_low": -2.0, "brier_high": -0.1, "brier_verdict": "clear", "ap_low": -1.0, "ap_high": 3.0, "ap_verdict": "no clear difference"}
    two = one | {"block_weeks": 2, "brier_low": -2.5, "brier_high": 0.1, "brier_verdict": "no clear difference", "ap_low": 0.1, "ap_high": 2.0, "ap_verdict": "clear"}
    out = side_by_side(pd.DataFrame([one, two])).iloc[0]
    assert out["brier_verdict_wider"] == "no clear difference" and out["brier_changes"]
    assert out["ap_verdict_wider"] == "no clear difference" and not out["ap_changes"]


# ---- alert levels ----

def test_recency_weights_fall_by_the_factor_each_year():
    level = sc.add_alerts(calibration(), 0.1, 0.8)[1].iloc[0]
    assert level["weighted_evidence"] == pytest.approx(12 * (1 + 0.8 + 0.64)) and level["enough_evidence"]


def test_recency_listens_more_to_the_newest_year():
    rows = calibration(chance=(0.1, 0.5, 0.5))  # only the oldest year had low chances
    equal, recent = (sc.add_alerts(rows, 0.3, f)[1]["alert_level"].iloc[0] for f in (1.0, 0.5))
    assert equal == 0.1 and recent == 0.5


def test_too_little_evidence_gives_always_alert_not_a_level():
    rows = calibration(episodes=(4, 4, 4))  # 12 episodes: enough unweighted, 9.76 when weighted
    assert sc.add_alerts(rows, 0.1)[1]["enough_evidence"].iloc[0]
    alerts, level = sc.add_alerts(rows, 0.1, 0.8)
    assert level["alert_level"].iloc[0] == ALWAYS_ALERT and not level["enough_evidence"].iloc[0] and alerts["alert"].all()
    assert not sc.add_alerts(calibration(episodes=(6, 6, 6)), 0.05)[1]["enough_evidence"].iloc[0]  # 5% needs 19


@pytest.mark.parametrize("factor", [1.0, 0.8])
def test_the_evaluated_year_never_moves_the_level(factor):
    rows = calibration(chance=(0.2, 0.4, 0.6))
    changed = rows.copy()
    changed.loc[changed["role"] == "evaluate", ["chance", "imd"]] = [0.0, 0.0]
    pd.testing.assert_frame_equal(sc.add_alerts(rows, 0.2, factor)[1], sc.add_alerts(changed, 0.2, factor)[1])


# ---- scoring rules ----

def test_rule_scores_match_simple_sums():
    rows = make_rows().rename(columns={"model": "rule"})
    scores, changes = ar.score_rules(rows, "imd", [("a", "b"), ("a", "a")])
    one, got = rows[rows["rule"] == "a"], scores.set_index("rule").loc["a"]
    want = alert_scores(one["alert"], one["imd"])
    assert all(got[k] == pytest.approx(want[k]) for k in ("miss_rate", "false_alarm_ratio", "csi"))
    assert got["alerts_per_district_season"] == want["alerts"] / 2 and got["false_alarms_per_district_season"] == want["false_alarms"] / 2
    assert changes["csi"][0] == pytest.approx(got["csi"] - scores.set_index("rule").loc["b", "csi"])
    assert (changes.loc[1, [f"{m}_verdict_{w}w" for m in ar.MEASURES for w in (1, 2)]] == "no clear difference").all()


def test_an_episode_across_two_blocks_is_counted_once():
    alert, y, episode = np.array([True, False, True]), np.ones(3), np.array([0, 0, 1])
    draws = np.array([[1, 1], [2, 0], [0, 2]])  # episode 0 starts in block 0 and ends in block 1
    out = ar.measure(alert, y, episode, np.array([0, 1, 1]), draws, 120)["miss_rate_by_episode"]
    np.testing.assert_allclose(out, [0.25, 0.5, 0.0])


def test_rules_on_different_rows_are_refused():
    with pytest.raises(ValueError, match="same rows"):
        ar.score_rules(make_rows().rename(columns={"model": "rule"}).drop(index=3), "imd")


def test_target_wording():
    assert ar.against_target(0.10, 0.02, 0.10) == "at or below target"
    assert ar.against_target(0.12, 0.05, 0.10) == "above target, but not clearly"
    assert ar.against_target(0.20, 0.11, 0.10) == "clearly above target"


@pytest.mark.parametrize(("equal", "recent", "miss_high", "false_high", "use"), [
    (0.15, 0.08, -0.01, 0.5, True), (0.15, 0.08, 0.01, -0.5, False), (0.05, 0.08, 0.5, -0.01, True), (0.05, 0.08, -0.5, 0.01, False), (0.05, 0.12, -0.5, -0.5, False)])
def test_recency_must_be_clearly_better(equal, recent, miss_high, false_high, use):
    change = pd.Series({f"{n}_high_{w}w": v for n, v in (("miss_rate_by_episode", miss_high), ("false_alarm_ratio", false_high)) for w in (1, 2)})
    assert ar.prefer_recency(pd.Series({"miss_rate_by_episode": equal}), pd.Series({"miss_rate_by_episode": recent}), change, 0.10) is use
    if use:  # one block length is not enough
        assert not ar.prefer_recency(pd.Series({"miss_rate_by_episode": equal}), pd.Series({"miss_rate_by_episode": recent}), change.where(~change.index.str.endswith("2w"), 0.1), 0.10)


def test_a_rule_without_evidence_gets_a_note_and_no_numbers(monkeypatch):
    monkeypatch.setattr(choose_alerts, "comparisons", lambda: [("a", "b")])
    monkeypatch.setattr(choose_alerts, "SCOPES", [("all", lambda r: r["evaluate"] > 0)])
    rows = make_rows().rename(columns={"model": "rule"})
    levels = pd.DataFrame({"threshold_mm": 64.5, "rule": ["a", "b"], "evaluate": 2006, "enough_evidence": [False, True]})
    scores, changes = choose_alerts.score_everything(rows, levels)
    a, b = (scores[scores["rule"] == r] for r in "ab")
    assert a["note"].str.startswith("always alert: too little evidence (2006)").all() and a["miss_rate"].isna().all()
    assert (b["note"] == "").all() and b["miss_rate"].notna().all() and changes.empty
