"""Tests for the extra test on 2021-2025. All rain and forecasts here are made up, also where the dates say 2021 or 2022."""
import subprocess
from datetime import date

import final_test_2021_2025 as ft
import numpy as np
import pandas as pd
import pytest
from test_model_table import CELLS, TERRAIN, build, forecast

from kerala_rain import frozen_test as fr
from kerala_rain.extra_fields import EXTRA_FEATURES
from kerala_rain.model_table import FEATURES

HOME = CELLS[CELLS["state"] == "Kerala"].reset_index(drop=True)
LAND = TERRAIN[TERRAIN["state"] == "Kerala"].reset_index(drop=True)
YEARS = (2021, 2022)
LOCKED = "**State: LOCKED.**\n| Commit ID | `0123abc` |"
READY = {"phrase": "unlock the 2021-2025 test", "lock": LOCKED, "lock_committed": True, "code_locked": True, "values_match": True, "missing": [], "already_run": False}
FITS = pd.DataFrame([{"evaluate": 2019, "threshold_mm": mm, "model": m, "setting": "today+previous, 4 leaves, 100 trees", "calibration_intercept": 0.1, "calibration_slope": 0.9}
                     for mm in (64.5, 115.6) for m in ("corrected forecast", fr.MAIN_MODEL)])


def with_extras(table: pd.DataFrame) -> pd.DataFrame:
    return table.assign(**{name: table["fc2_mean_mm"] * k for k, name in enumerate(EXTRA_FEATURES, 1)})


@pytest.fixture(scope="module")
def history() -> pd.DataFrame:
    made = build(years=range(2000, 2016))[0]
    made = made[made["state"] == "Kerala"].reset_index(drop=True)
    return with_extras(made.assign(fc2_mean_mm=made["imd_max_mm"] / 1.5))  # as in `new_world`, the forecast knows the rain


@pytest.fixture(scope="module")
def models(history) -> dict:
    return fr.fit_frozen(history, FITS)


def new_world(late: int = 0, missing=()):
    """(seasons, features, observed rain) where the forecast knows the rain, `late` days off."""
    rng, days = np.random.default_rng(5), pd.date_range("2021-01-01", "2022-12-31")
    wet = pd.Series(rng.gamma(0.6, 30, len(days)), index=days)
    parts = []
    for k, district in enumerate(("A", "B")):
        low = wet.to_numpy() * rng.uniform(0.8, 1.2, len(days)) + k
        parts.append(pd.DataFrame({"state": "Kerala", "district": district, "imd_label": days, "rain_max_mm": 1.5 * low, "rain_mean_mm": low,
                                   "imerg_max_mm": low * rng.uniform(0.6, 1.4, len(days)), "imerg_mean_mm": low}))
    seasons = []
    for year in YEARS:
        season = forecast(year, seed=year)
        known = wet.shift(late).reindex(season["target_label"].values).to_numpy("f4")
        season["rain_mm"] = season["rain_mm"] * 0.02 + known[None, :, None, None, None]
        for lead, day in missing:
            if pd.Timestamp(day).year == year:
                season["rain_mm"].loc[{"lead": lead, "target_label": day}] = np.nan
        seasons.append(season)
    inits = np.concatenate([s["init_date"].sel(lead=2).values for s in seasons])
    features = pd.concat([pd.DataFrame({"init_date": inits, "state": "Kerala", "district": d}).assign(**dict.fromkeys(EXTRA_FEATURES, 20.0)) for d in ("A", "B")])
    return seasons, features, pd.concat(parts, ignore_index=True)


def pretend_run(models, history, folder, **world):
    seasons, features, daily = new_world(**{k: v for k, v in world.items() if k != "gaps"})
    return ft.run_test(models, history, seasons, features, daily, HOME, LAND, folder / "results", folder / "private", world.get("gaps", ()))


# ---- the lock ----

def test_everything_ready_is_the_only_way_in():
    assert ft.reasons_to_refuse(**READY) == []


@pytest.mark.parametrize(("change", "reason"), [
    ({"phrase": "unlock the test"}, "phrase"), ({"phrase": "Unlock the 2021-2025 test"}, "phrase"), ({"phrase": ""}, "phrase"),
    ({"lock": LOCKED + "\nDRAFT"}, "LOCKED"), ({"lock": "| Commit ID | 0123abc |"}, "LOCKED"), ({"lock": "**State: LOCKED.**\n| Commit ID | |"}, "no commit ID"),
    ({"lock_committed": False}, "not committed"), ({"code_locked": False}, "differ from the commit"), ({"values_match": False}, "frozen value"),
    ({"missing": ["a", "b"]}, "2 inputs"), ({"already_run": True}, "runs once")])
def test_each_missing_step_keeps_the_test_locked(change, reason):
    refused = ft.reasons_to_refuse(**READY | change)
    assert len(refused) == 1 and reason in refused[0]


def test_lock_file_and_code_must_really_be_committed(tmp_path):
    def git(*args):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *args], cwd=tmp_path, check=True, capture_output=True, text=True).stdout.strip()

    git("init")
    for name in ("lock.md", "code.py"):
        (tmp_path / name).write_text("one")
    assert not ft.is_committed(("lock.md",), tmp_path)
    git("add", ".")
    assert not ft.is_committed(("lock.md",), tmp_path)  # staged is not committed
    git("commit", "-m", "x")
    commit = git("rev-parse", "HEAD")
    assert ft.is_committed(("lock.md",), tmp_path) and ft.code_is_locked(commit, tmp_path, ("code.py",)) and not ft.code_is_locked(None, tmp_path, ("code.py",))
    (tmp_path / "lock.md").write_text("two")
    assert not ft.is_committed(("lock.md",), tmp_path) and ft.code_is_locked(commit, tmp_path, ("code.py",))
    (tmp_path / "code.py").write_text("two")
    git("commit", "-am", "y")
    assert ft.is_committed(("code.py",), tmp_path) and not ft.code_is_locked(commit, tmp_path, ("code.py",))  # committed, but not the locked code


def test_a_refused_run_opens_nothing_and_leaves_no_trace(tmp_path, monkeypatch):
    lock = tmp_path / "lock.md"
    lock.write_text("**State: DRAFT.**")
    monkeypatch.setattr(ft, "LOCK", lock)
    monkeypatch.setattr(ft, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(ft, "ROOT", tmp_path)
    monkeypatch.setattr(ft, "missing_inputs", list)
    monkeypatch.setattr(ft, "is_committed", lambda *a: False)
    monkeypatch.setattr(ft, "saved_rows", lambda: pytest.fail("data was opened"))
    for phrase in ("please", ft.PHRASE):
        with pytest.raises(SystemExit, match="REFUSED"):
            ft.real_test(phrase)
    assert not (tmp_path / "results").exists()


def test_shared_functions_refuse_new_years_until_opened():
    seasons, features, daily = new_world()
    for attempt in (lambda: fr.date_check(seasons, daily, HOME), lambda: fr.new_table(seasons, features, daily, HOME, LAND), lambda: fr.observed_daily([2021], HOME)):
        with pytest.raises(PermissionError, match="unlocks"):
            attempt()
    for year in (2020, 2026):
        with pytest.raises(PermissionError, match="only 2021-2025"):
            fr.refuse_new_years([year], opened=True)
    fr.refuse_new_years([2019], opened=False)


def test_script_and_lock_file_hold_the_same_frozen_values():
    lock = ft.LOCK.read_text(encoding="utf-8")
    assert ft.frozen_values_match(lock) and not ft.frozen_values_match(lock.replace("0.298479", "0.3"))


# ---- the frozen models ----

def test_frozen_models_refuse_other_training_years(history):
    for rows in (history[history["year"] < 2015], pd.concat([history, history[history["year"] == 2015].assign(year=2016)])):
        with pytest.raises(ValueError, match="2000-2015 only"):
            fr.fit_frozen(rows, FITS)


def test_saved_calibration_is_used_and_order_is_kept(models, history):
    rows = history[history["year"] == 2015]
    made = fr.predict(models, rows).pivot(index=["target_label", "district"], columns=["model", "threshold_mm"], values="chance")
    assert (made[fr.MAIN_MODEL, 115.6] <= made[fr.MAIN_MODEL, 64.5]).all() and made.notna().all().all() and made.shape == (len(rows), 8)
    half = fr.with_calibration(lambda r: np.full(len(r), 0.5), 0.1, 0.9)(rows)
    assert half == pytest.approx(1 / (1 + np.exp(-0.1)))


def test_new_rain_changes_scores_but_never_predictions_or_limits(models, history, tmp_path):
    seasons, features, daily = new_world()
    table, _ = fr.new_table(seasons, features, daily, HOME, LAND, opened=True)
    before = fr.predict(models, table)
    other = table.assign(imd_max_mm=table["imd_max_mm"].to_numpy()[::-1], imerg_max_mm=0.0)
    pd.testing.assert_frame_equal(before, fr.predict(models, other))
    limits = [fr.score_everything(before, history, t)[1]["imerg_limit_mm"] for t in (table, other)]
    pd.testing.assert_series_equal(*limits)


# ---- dates and gaps ----

def test_date_check_passes_only_when_the_days_line_up(models, history, tmp_path, monkeypatch):
    assert pretend_run(models, history, tmp_path / "good")["verdicts"].shape[0] == 8
    monkeypatch.setattr(fr, "score_everything", lambda *a: pytest.fail("scored although the dates are wrong"))
    monkeypatch.setattr(fr, "new_table", lambda *a, **k: pytest.fail("paired although the dates are wrong"))
    for late in (-1, 1):
        folder = tmp_path / f"late{late}"
        with pytest.raises(SystemExit, match="shift 0 is not the highest"):
            pretend_run(models, history, folder, late=late)
        assert [p.name for p in (folder / "results").iterdir()] == ["date_check.csv"] and not list((folder / "private").iterdir())


def test_a_recorded_gap_leaves_every_model_and_an_unrecorded_one_stops(models, history, tmp_path):
    holes = [(2, "2021-07-10"), (3, "2021-07-11")]  # both rain days served by the start of 8 July
    tables = pretend_run(models, history, tmp_path, missing=holes, gaps={date(2021, 7, 8): "NOAA has no file"})
    assert (tables["brier"].query("scope == '2021-2022'")["district_days"] == 2 * (244 - 2)).all()
    lost = pd.read_csv(tmp_path / "results" / "lost_rows.csv")
    assert sorted(lost["target_label"].unique()) == ["2021-07-10", "2021-07-11"] and len(lost) == 4
    with pytest.raises(ValueError, match="without a recorded gap"):
        pretend_run(models, history, tmp_path / "b", missing=holes)


# ---- verdicts ----

@pytest.mark.parametrize(("measured", "low", "episodes", "want"), [
    (0.10, 0.05, 10, "met"), (0.1001, 0.10, 10, "above target, not clearly"), (0.2, 0.1001, 10, "clearly missed"), (0.0, 0.0, 9, "not enough evidence"), (np.nan, np.nan, 0, "not enough evidence")])
def test_limit_wording_is_the_one_in_the_lock_file(measured, low, episodes, want):
    assert fr.limit_verdict(measured, low, 0.10, episodes) == want


def test_skill_wording_is_the_one_in_the_lock_file():
    assert [fr.skill_verdict(*ends) for ends in ((-2, -1), (-1, 0), (0, 1), (1, 2))] == ["clearly better", "no clear difference", "no clear difference", "clearly worse"]
    with pytest.raises(ValueError):
        fr.skill_verdict(np.nan, np.nan)


def test_met_with_a_wide_interval_says_so_in_the_same_sentence():
    row = {"test": "A", "record": "IMD", "verdict": "met", "measured": 0.08, "low": 0.02, "high": 0.15, "limit": 0.10}
    assert fr.sentence(row) == "A, IMD: met, 8.0% [2.0%, 15.0%], but the interval goes past the 10% limit."
    assert "past" not in fr.sentence(row | {"high": 0.10})
    assert "nan" not in fr.sentence(row | {"verdict": "not enough evidence", "measured": np.nan})


def test_difference_is_always_main_minus_reference():
    pair = {"brier_a_minus_b": 1.0, "brier_low": 0.5, "brier_high": 2.0}
    assert fr.against_reference(pair | {"model_a": fr.MAIN_MODEL, "model_b": "climatology"}) == {"reference": "climatology", "brier_difference": 1.0, "low": 0.5, "high": 2.0}
    assert fr.against_reference(pair | {"model_a": "climatology", "model_b": fr.MAIN_MODEL}) == {"reference": "climatology", "brier_difference": -1.0, "low": -2.0, "high": -0.5}


# ---- a whole pretend run ----

def test_pretend_run_gives_every_planned_table_and_hand_counted_numbers(models, history, tmp_path):
    tables = pretend_run(models, history, tmp_path)
    seen = pd.read_parquet(tmp_path / "private" / "predictions.parquet")
    main = seen[(seen["model"] == fr.MAIN_MODEL) & (seen["threshold_mm"] == 64.5)]
    v = tables["verdicts"]
    assert v["record"].tolist() == ["IMD"] * 4 + ["IMERG"] * 4 and v["test"].str[0].tolist() == list("ABCC") * 2
    for record, column in (("IMD", "imd"), ("IMERG", "imerg")):
        on, real = main["chance"] >= 0.298479, main[column] == 1
        assert on.sum() > 20
        assert v.query("record == @record").iloc[1]["measured"] == pytest.approx((on & ~real).sum() / on.sum())
        one = tables["brier"].query("record == @record and scope == '2021-2022' and threshold_mm == 64.5 and block_weeks == 1").set_index("model")["brier"]
        assert one[fr.MAIN_MODEL] == pytest.approx(((main["chance"] - main[column]) ** 2).mean()) and set(one.index) == set(fr.MODELS)
        assert v.query("record == @record").iloc[2]["measured"] == pytest.approx(1 - one[fr.MAIN_MODEL] / one["climatology"])
    names = {p.stem for p in (tmp_path / "results").glob("*.csv")}
    assert names == {"date_check", "lost_rows", "verdicts", "signals", "brier", "brier_differences", "misses_by_agreement", "reliability", "counts_204", "imerg_left_out", "wayanad_2024"}
    assert all((pd.read_csv(p)["label"] == fr.LABEL).all() for p in (tmp_path / "results").glob("*.csv"))
    assert not any("accuracy" in c for t in tables.values() for c in t) and "skill_vs_climatology" in tables["brier"]
    assert tables["brier"].query("threshold_mm == 115.6")[fr.SKILLS].isna().all().all() and set(tables["counts_204"]["record"]) == {"IMD"}
    said = (tmp_path / "results" / "summary.md").read_text(encoding="utf-8")
    assert all(s in said for s in v["sentence"]) and "reanalysis" in said and "0.5 degree" in said


def test_case_study_shows_the_days_around_30_july_2024():
    days = pd.date_range("2024-07-20", "2024-08-10")
    rows = pd.DataFrame({"init_date": days - pd.Timedelta(days=2), "target_label": days, "district": "Wayanad", "chance": np.linspace(0, 1, len(days)), "imd_max_mm": 1.0, "imerg_max_mm": 1.0,
                         "imerg_limit_mm": 60.0, "imd": 0.0, "imerg": 0.0})
    out = fr.case_study(pd.concat([rows, rows.assign(district="Idukki")]))
    assert (out["target_label"].min(), out["target_label"].max(), len(out)) == (pd.Timestamp("2024-07-27"), pd.Timestamp("2024-08-02"), 7)
    assert (out[fr.STRONG] <= out[fr.SIGNAL]).all()


# ---- input shift ----

def test_forecast_only_features_equal_those_of_the_table():
    seasons, features, daily = new_world()
    table, _ = fr.new_table(seasons, features, daily, HOME, LAND, opened=True)
    made = pd.concat([fr.forecast_only(s, HOME) for s in seasons]).merge(table, on=["state", "district", "target_label"], suffixes=("", "_table"), validate="one_to_one")
    names = [*FEATURES["forecast"], *FEATURES["previous_day_forecast"]]
    assert len(made) == len(table) and all(np.array_equal(made[c], made[f"{c}_table"]) for c in names)


def test_shift_of_inputs_is_measured_in_old_spreads():
    out = fr.shift_of_inputs(pd.DataFrame({"x": [1.0, 2.0, 3.0]}), pd.DataFrame({"x": [3.0, 4.0, 5.0]}), ["x"]).iloc[0]
    assert out["moved_by_sd"] == 2 and out["reforecast_rows"] == 3
