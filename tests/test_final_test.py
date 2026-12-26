"""Tests for the final-test script. All rain here is synthetic, and nothing opens 2010-2019."""
import final_test as ft
import numpy as np
import pandas as pd
import pytest
from audit_baselines import spoiled
from audit_borrowing import without_550
from test_model_table import build

from kerala_rain import baselines as bl
from kerala_rain import borrowing as bo
from kerala_rain.splits import refuse_locked, split_for

READY = {"phrase": "unlock the test", "lock": "| Commit ID | `0123abc` |", "code_unchanged": True, "features_ready": True, "already_run": False, "repeat": False}


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    made = build(years=range(2000, 2007))[0]
    made["fc2_mean_mm"] = 0.4 * made["imd_max_mm"] + np.random.default_rng(3).gamma(2, 8, len(made))
    return made


# ---- the lock ----

def test_everything_ready_is_the_only_way_in():
    assert ft.reasons_to_refuse(**READY) == []


@pytest.mark.parametrize(("change", "reason"), [
    ({"phrase": "unlock"}, "phrase"), ({"phrase": "Unlock the test"}, "phrase"), ({"lock": "State: DRAFT\n| Commit ID | 0123abc |"}, "DRAFT"),
    ({"lock": "| Commit ID | *(owner fills in)* |"}, "no commit ID"), ({"code_unchanged": False}, "differs"), ({"features_ready": False}, "not built"),
    ({"already_run": True}, "runs once"), ({"repeat": True}, "there is none")])
def test_each_missing_step_keeps_the_test_locked(change, reason):
    refused = ft.reasons_to_refuse(**READY | change)
    assert len(refused) == 1 and reason in refused[0]


def test_a_repeat_is_allowed_only_after_the_first_run():
    assert ft.reasons_to_refuse(**READY | {"already_run": True, "repeat": True}) == []


def test_shared_code_refuses_test_years_unless_told():
    with pytest.raises(PermissionError, match="2010"):
        bl.load_rows([2009, 2010])
    with pytest.raises(PermissionError):
        bo.run_trust(pd.DataFrame(), split_for(2010), 64.5, bl.LIGHTGBM, "today, 4 leaves, 100 trees", [bo.VERSIONS[0]])
    refuse_locked([2000, 2009])
    refuse_locked([2010], unlocked=True)


# ---- the plan ----

def test_scopes_cover_what_the_lock_file_asks():
    years = pd.DataFrame({"evaluate": range(2010, 2020)})
    picked = {name: years.loc[pick(years), "evaluate"].tolist() for name, pick in ft.TEST_SCOPES}
    assert picked["2010-2019"] == list(range(2010, 2020)) and picked["2013-2019"] == list(range(2013, 2020)) and picked["2018"] == [2018]
    assert picked["without 2018 and 2019"] == list(range(2010, 2018)) and len(picked) == 13


def test_only_planned_comparisons_are_kept_and_point_the_right_way():
    names = sorted({m for pair in ft.PAIRS for m in pair})
    rows = [{"threshold_mm": 64.5, "scope": "s", "record": "IMD", "block_weeks": w, "model_a": a, "model_b": b, "brier_a_minus_b": i - k, "brier_low": i - k - 1.0,
             "brier_high": i - k + 1.0, "brier_verdict": "", "ap_a_minus_b": 0.0, "ap_low": -1.0, "ap_high": 1.0, "ap_verdict": ""}
            for w in (1, 2) for i, a in enumerate(names) for k, b in enumerate(names) if i < k]
    out = ft.planned(pd.DataFrame(rows))
    assert set(zip(out["model_a"], out["model_b"], strict=True)) == set(ft.PAIRS) and len(out) == len(ft.PAIRS)
    assert all(r.brier_a_minus_b == names.index(r.model_a) - names.index(r.model_b) for r in out.itertuples())


def test_the_550_run_loses_only_that_district_and_those_days():
    days = pd.date_range("2007-08-09", "2007-08-22")
    rows = pd.concat([pd.DataFrame({"district": d, "target_label": days}) for d in ("Uttara Kannada", "Udupi")], ignore_index=True)
    kept = without_550(rows)
    assert (kept["district"] == "Udupi").sum() == len(days)
    assert kept.loc[kept["district"] == "Uttara Kannada", "target_label"].dt.strftime("%m-%d").tolist() == ["08-09", "08-10", "08-21", "08-22"]


def test_later_years_never_change_a_final_prediction(table, monkeypatch):
    monkeypatch.setattr(ft, "in_parallel", lambda work, jobs: [work(j) for j in jobs])
    monkeypatch.setattr(ft, "LIMITS", (64.5,))
    monkeypatch.setattr(bl, "LGBM_SETTINGS", {k: v for k, v in bl.LGBM_SETTINGS.items() if "100 trees" in k})
    split, made = split_for(2006), []
    for rows in (table, spoiled(table, split_for(2006))):
        kerala = rows[rows["state"] == "Kerala"].reset_index(drop=True)
        joined = kerala.assign(fc2_pwat_mm=kerala["fc2_mean_mm"], fc2_cape_jkg=1.0, fc2_u850_ms=1.0)
        setting, _ = ft.choose_settings(kerala, [split], False)
        made.append((setting, ft.fit_all(rows, joined, setting, [split], False)[0]))
    assert made[0][0] == made[1][0]
    pd.testing.assert_series_equal(made[0][1]["chance"], made[1][1]["chance"])
    assert set(made[0][1]["model"]) == {bl.CLIMATOLOGY, bl.RAW, bl.CORRECTED, bl.CSGD, ft.NEITHER, ft.MINE, ft.BORROW, ft.BORROW_550}


# ---- the rehearsal notices a difference ----

def test_same_table_notices_a_wrong_number_a_gap_and_a_lost_row():
    saved = pd.DataFrame({"k": [1, 2], "v": [0.5, np.nan]})
    check = lambda made: ft.same_table("t", made, saved, ["k"], ["v"])["same"]
    assert check(saved.copy())
    assert not check(saved.assign(v=[0.5001, np.nan])) and not check(saved.assign(v=[0.5, 0.1])) and not check(saved[:1])
