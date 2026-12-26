"""The extra test on June-September 2021-2025, exactly as docs/TEST_LOCK_2021_2025.md plans it. By default it only rehearses on saved pre-2020 results.

    python scripts/final_test_2021_2025.py                    rehearsal: the saved results must come back. Reads nothing after 2019
    python scripts/final_test_2021_2025.py --input-shift      after the download: operational forecasts beside the reforecast. No observed rain
    python scripts/final_test_2021_2025.py --unlock "PHRASE"  the real test, once, started by the owner. The phrase is in the lock file

It refuses the real test unless the lock file is final and committed, the code is the locked code, and every input is there.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from build_extra import FEATURES_FILE, FEATURES_TEST
from choose_alerts import MAIN_TARGET, rule_name
from choose_alerts import load_rows as strong_rows
from choose_strong_signal import SIGNAL as OLD_SIGNAL
from choose_strong_signal import all_signals
from final_test import largest_gap, lock_commit, same_table
from get_operational import STARTS
from run_extra import WITH_EXTRA

from kerala_rain import frozen_test as fr
from kerala_rain.baselines import CORRECTED, load_development_rows, load_rows
from kerala_rain.config import SEASON_MONTHS
from kerala_rain.districts import cell_table, study_districts
from kerala_rain.extra_fields import (
    EXTRA_FEATURES,
    district_features,
    join_features,
    load_extra,
)
from kerala_rain.gefs import load_year_file, season_year
from kerala_rain.gefs_operational import (
    LEADS,
    OPERATIONAL_DIR,
    OPERATIONAL_GAPS,
    load_operational,
    problem_with_operational,
)
from kerala_rain.imerg import month_path
from kerala_rain.model_table import COLUMNS, FEATURES, TABLE_FILE, TERRAIN
from kerala_rain.observations import (
    BOUNDARY_FILE,
    GRID_LATS,
    GRID_LONS,
    ROOT,
    imd_path,
)
from kerala_rain.split_features import PLACE
from kerala_rain.splits import DEV_YEARS
from kerala_rain.strong_signal import LIMITED

REPORTS, LOCK = ROOT / "reports", ROOT / "docs" / "TEST_LOCK_2021_2025.md"
SAVED = REPORTS / "final"                                     # the 2010-2019 test: read, never written
RESULTS = REPORTS / "final_2021_2025"
PRIVATE = ROOT / "data" / "interim" / "final_2021_2025"       # daily rain stays out of git
SHIFT_FILE, REHEARSAL_FILE = REPORTS / "extra_test_input_shift.csv", REPORTS / "extra_test_rehearsal.csv"
PHRASE = "unlock the 2021-2025 test"
SETTING = "today+previous, 8 leaves, 400 trees"
CODE = ("src", "scripts", "tests", "pyproject.toml", "requirements-lock.txt", "reports/final/fits.csv", "reports/final/levels_10.csv", "reports/strong_signal_choice.csv")
REPRODUCED = (fr.MAIN_MODEL, fr.CLIMATOLOGY, CORRECTED)
SAME = 1e-6
WORKERS = 4


# ---- may the test run? ----

def git(*args: str, root: Path = ROOT) -> tuple[int, str]:
    done = subprocess.run(["git", *args], check=False, cwd=root, capture_output=True, text=True, encoding="utf-8")
    return done.returncode, done.stdout.strip()


def is_committed(paths: tuple[str, ...], root: Path = ROOT) -> bool:
    """Every path is known to git, and nothing in it is changed, staged or new."""
    return all(git("ls-files", "--error-unmatch", "--", p, root=root)[0] == 0 for p in paths) and git("status", "--porcelain", "--", *paths, root=root) == (0, "")


def code_is_locked(commit: str | None, root: Path = ROOT, code: tuple[str, ...] = CODE) -> bool:
    return commit is not None and git("diff", "--quiet", commit, "--", *code, root=root)[0] == 0 and is_committed(code, root)


def reasons_to_refuse(phrase: str, lock: str, lock_committed: bool, code_locked: bool, values_match: bool, missing: list[str], already_run: bool) -> list[str]:
    """Everything that must be put right first. Empty means go."""
    name, out = LOCK.name, []
    if phrase != PHRASE:
        out.append(f'the phrase must be exactly "{PHRASE}"')
    if re.search(r"\bDRAFT\b", lock) or not re.search(r"^\*\*State: LOCKED\b", lock, re.MULTILINE):
        out.append(f"the state line of {name} does not say LOCKED")
    if not lock_committed:
        out.append(f"{name} is not committed, or was changed after its commit")
    if lock_commit(lock) is None:
        out.append(f"{name} has no commit ID")
    elif not code_locked:
        out.append(f"the code or the frozen values differ from the commit in {name}, or are not committed")
    if not values_match:
        out.append("a frozen value differs between the script, the lock file and the saved results")
    if missing:
        out.append(f"{len(missing)} inputs are missing or damaged, for example {', '.join(missing[:3])}")
    if already_run:
        out.append("the test has already been started; it runs once. After a crash, write the reason in the lock file first")
    return out


def frozen_values_match(lock: str) -> bool:
    levels, strong = pd.read_csv(SAVED / "levels_10.csv"), pd.read_csv(REPORTS / "strong_signal_choice.csv")
    signal = levels.query("threshold_mm == 64.5 and evaluate == 2019 and model == @fr.MAIN_MODEL")["alert_level"].tolist()
    setting = pd.read_csv(SAVED / "fits.csv").query("threshold_mm == 64.5 and evaluate == 2019 and model == @fr.MAIN_MODEL")["setting"].tolist()
    return (signal == [fr.LEVELS[fr.SIGNAL]] and strong.loc[strong["picked"], "frozen_level"].tolist() == [fr.LEVELS[fr.STRONG]] and setting == [SETTING]
            and SETTING in lock and all(f"**{v}**" in lock for v in fr.LEVELS.values()) and PHRASE in lock and fr.MAIN_MODEL == WITH_EXTRA)


def missing_inputs() -> list[str]:
    """Names of absent or damaged inputs. The training tables must be the ones the 2010-2019 test used."""
    used = json.loads((SAVED / "run_info.json").read_text(encoding="utf-8"))["inputs_sha256"]
    out = [f.name for f in (TABLE_FILE, FEATURES_FILE, FEATURES_TEST) if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != used[f.name]]
    files = [imd_path(y) for y in fr.NEW_YEARS] + [month_path(y, m) for y in fr.NEW_YEARS for m in SEASON_MONTHS]
    out += [f.name for f in files if not f.is_file()]
    out += [f"forecast start {i}" for i in STARTS if i not in OPERATIONAL_GAPS and problem_with_operational(i)]
    return out if SHIFT_FILE.is_file() else [*out, SHIFT_FILE.name]


def open_test(phrase: str) -> None:
    lock = LOCK.read_text(encoding="utf-8")
    if phrase != PHRASE:  # the slow checks are not worth starting
        raise SystemExit("REFUSED, the test stays locked:\n- " + "\n- ".join(reasons_to_refuse(phrase, lock, True, True, True, [], False)))
    refused = reasons_to_refuse(phrase, lock, is_committed((LOCK.relative_to(ROOT).as_posix(),)), code_is_locked(lock_commit(lock)), frozen_values_match(lock),
                                missing_inputs(), (RESULTS / "started.txt").exists())
    if refused:
        raise SystemExit("REFUSED, the test stays locked:\n- " + "\n- ".join(refused))


# ---- inputs ----

def kerala_cells() -> pd.DataFrame:
    cells = cell_table(study_districts(gpd.read_file(BOUNDARY_FILE)), GRID_LATS, GRID_LONS)
    return cells[cells["state"] == "Kerala"].reset_index(drop=True)


def saved_rows() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(Kerala rows of 2000-2019, the same with the extra fields and without their gap date), as the 2010-2019 test used them."""
    here, _ = load_rows(range(2000, 2020), unlocked=True)  # that test is finished: this rebuilds its 2019 model
    return here, join_features(here, pd.concat([pd.read_parquet(f) for f in (FEATURES_FILE, FEATURES_TEST)], ignore_index=True))[0]


def operational_season(year: int) -> xr.Dataset:
    return season_year(year, LEADS, OPERATIONAL_DIR)


def extra_rows(season: xr.Dataset, cells: pd.DataFrame, load) -> pd.DataFrame:
    """Moisture, CAPE and wind for every start that serves this season at lead 2, except recorded gaps."""
    inits = [pd.Timestamp(i).date() for i in season["init_date"].sel(lead=2).values]
    return pd.concat([district_features(load(i), cells) for i in inits if i not in OPERATIONAL_GAPS], ignore_index=True)


def operational_inputs(cells: pd.DataFrame) -> tuple[list[xr.Dataset], pd.DataFrame]:
    with ProcessPoolExecutor(WORKERS) as pool:
        seasons = list(pool.map(operational_season, fr.NEW_YEARS))
        return seasons, pd.concat(pool.map(partial(extra_rows, cells=cells, load=load_operational), seasons), ignore_index=True)


# ---- the run ----

def reproduction(models: dict, joined: pd.DataFrame) -> pd.DataFrame:
    """The frozen models must give the saved 2019 chances and Signals again."""
    made = fr.predict(models, joined[joined["year"] == 2019])
    saved = pd.read_parquet(SAVED / "predictions.parquet").query("evaluate == 2019 and role == 'evaluate'")
    out = []
    for name in REPRODUCED:
        n, gap = largest_gap(made[made["model"] == name], saved)
        out.append({"check": f"{name}: saved 2019 chances", "compared": n, "largest_gap": gap, "same": n == 2 * 1708 and gap < SAME})
    key = ["target_label", "district"]
    pick = "model == @fr.MAIN_MODEL and threshold_mm == 64.5"
    both = made.query(pick).merge(saved.query(pick)[[*key, "alert"]], on=key, validate="one_to_one")
    wrong = int(((both["chance"] >= fr.LEVELS[fr.SIGNAL]) != both["alert"]).sum())
    return pd.DataFrame([*out, {"check": "saved 2019 Signals", "compared": len(both), "largest_gap": wrong, "same": len(both) == 1708 and wrong == 0}])


def run_test(models: dict, history: pd.DataFrame, seasons: list[xr.Dataset], features: pd.DataFrame, daily: pd.DataFrame, cells: pd.DataFrame,
             terrain: pd.DataFrame, results: Path, private: Path, gaps=OPERATIONAL_GAPS) -> dict[str, pd.DataFrame]:
    """Date check, then predictions, then scores. Called only after `open_test`, or by tests with made-up data."""
    def save(name: str, data: pd.DataFrame) -> None:
        data.assign(label=fr.LABEL).to_csv(results / f"{name}.csv", index=False, float_format="%.6f")

    results.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    dates = fr.date_check(seasons, daily, cells, opened=True)
    save("date_check", dates)
    print(dates.round(3).to_string(index=False), flush=True)
    if not dates["shift_0_highest"].iloc[0]:
        raise SystemExit("STOP: shift 0 is not the highest, so no score was worked out. Find the cause. Never move dates to improve the match.")
    table, lost = fr.new_table(seasons, features, daily, cells, terrain, gaps, opened=True)
    want = sum(s.sizes["target_label"] for s in seasons) * cells["district"].nunique()
    print(f"{len(table)} district-days scored, {len(lost)} lost to recorded gaps, {want} planned", flush=True)
    if len(table) + len(lost) != want:
        raise SystemExit("STOP: the row count is wrong")
    save("lost_rows", lost[["init_date", "target_label", *PLACE]])
    predictions = fr.predict(models, table)
    predictions.to_parquet(private / "raw_predictions.parquet", index=False)  # safe before any score is worked out
    tables, seen = fr.score_everything(predictions, history, table)
    seen.to_parquet(private / "predictions.parquet", index=False)
    for name, data in tables.items():
        if "threshold_mm" in data:
            data = data.assign(evidence=data["threshold_mm"].map({fr.MAIN: "main", fr.SECOND: "limited evidence", fr.COUNTS_ONLY: "counts only"}))
        save(name, data)
    (results / "summary.md").write_text(summary(tables), encoding="utf-8")
    return tables


def summary(tables: dict[str, pd.DataFrame]) -> str:
    v = tables["verdicts"]
    lines = ["# Extra test, operational forecasts, 2021-2025", "", "64.5 mm. IMD gives the main verdict; IMERG is beside it. Brackets are the wider of the 1-week and 2-week 95% intervals.", ""]
    lines += [f"- {s}" for s in v["sentence"]]
    lines += ["", "| Test | Record | Events | Episodes | Signal days per district per season | False alarms per district per season | Miss rate per episode | Plain share missed | False alarm ratio |",
              "|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r.test} | {r.record} | {r.events} | {r.episodes} | {r.signal_days_per_district_season:.1f} | {r.false_alarms_per_district_season:.1f} | "
              f"{r.miss_rate_by_episode:.1%} | {r.plain_miss_rate:.1%} | {r.false_alarm_ratio:.1%} |" for r in v[v["limit"].notna()].itertuples()]
    limits = ("**Limits.** The years and the forecast source changed together, so a change in skill cannot be put down to one of them. The operational runs start from NOAA's live analysis, "
              "the reforecast from a reanalysis; the effect on Kerala could not be measured. The 850 hPa wind is interpolated from 0.5 degree. "
              "\"Met\" describes these years and is not a guarantee. These are project signals, not IMD warnings.")
    return "\n".join([*lines, "", limits, ""])


def real_test(phrase: str) -> int:
    open_test(phrase)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "started.txt").write_text(f"started {pd.Timestamp.now():%Y-%m-%d %H:%M}, commit {git('rev-parse', 'HEAD')[1]}\n", encoding="utf-8")
    here, joined = saved_rows()
    models = fr.fit_frozen(joined[joined["year"].isin(fr.FROZEN.train)], pd.read_csv(SAVED / "fits.csv"))
    same = reproduction(models, joined)
    print(same.to_string(index=False), flush=True)
    if not same["same"].all():
        raise SystemExit("STOP: the frozen models do not give the saved 2019 predictions. No new year was opened")
    cells = kerala_cells()
    seasons, features = operational_inputs(cells)
    daily = fr.observed_daily(fr.NEW_YEARS, cells, opened=True)
    tables = run_test(models, here, seasons, features, daily, cells, here.groupby(PLACE)[list(TERRAIN)].first().reset_index(), RESULTS, PRIVATE)
    print("\n".join(tables["verdicts"]["sentence"]) + f"\nThe test has been run once. Results: {RESULTS}")
    return 0


# ---- before the lock: forecasts only ----

def input_shift() -> int:
    """Operational forecasts beside the reforecast. The observed columns are not even read."""
    waiting = [i for i in STARTS if i not in OPERATIONAL_GAPS and problem_with_operational(i)]
    if waiting:
        raise SystemExit(f"STOP: {len(waiting)} start dates are not downloaded yet")
    columns = [*FEATURES["forecast"], *FEATURES["previous_day_forecast"]]
    cells = kerala_cells()
    seasons, features = operational_inputs(cells)
    rain = pd.concat([fr.forecast_only(s, cells) for s in seasons], ignore_index=True)
    old = pd.read_parquet(TABLE_FILE, columns=columns, filters=[("state", "==", "Kerala")])
    extra = pd.concat([pd.read_parquet(f) for f in (FEATURES_FILE, FEATURES_TEST)], ignore_index=True)
    out = pd.concat([fr.shift_of_inputs(old, rain, columns), fr.shift_of_inputs(extra, features, EXTRA_FEATURES)], ignore_index=True)
    out.to_csv(SHIFT_FILE, index=False, float_format="%.4f")
    print(out.round(2).to_string(index=False) + "\nReported whatever it shows. It cannot change the model, the levels or the features.")
    return 0


# ---- rehearsal: saved pre-2020 results must come back ----

def rehearse_table(cells: pd.DataFrame, here: pd.DataFrame, joined: pd.DataFrame) -> dict:
    """Build 2019 from its raw files with the code that will build 2021-2025."""
    season = load_year_file(2019)
    made, _ = fr.new_table([season], extra_rows(season, cells, load_extra), fr.observed_daily([2019], cells), cells, here.groupby(PLACE)[list(TERRAIN)].first().reset_index())
    numbers = [c for c in (*COLUMNS, *EXTRA_FEATURES) if c not in ("init_date", "target_label", *PLACE)]
    return same_table("2019 table built from raw files", made, joined[joined["year"] == 2019], ["init_date", "target_label", *PLACE], numbers)


def rehearse_scores(here: pd.DataFrame) -> list[dict]:
    """Score the saved 2019 chances with the new code. Strong signal is left out: it is not worked out for 2010-2019 (docs/DECISIONS.md)."""
    keep = ["init_date", "target_label", "year", *PLACE, "role", "evaluate", "threshold_mm", "model", "chance"]
    saved = pd.read_parquet(SAVED / "predictions.parquet").query("evaluate == 2019 and role == 'evaluate' and model in @fr.MODELS")[keep]
    seen = fr.add_events(saved, here, [fr.FROZEN])
    scope = [("2019", lambda r: r["year"] == 2019)]
    scores, changes = fr.brier_scores(seen, scope)
    keys = ["threshold_mm", "scope", "record", "block_weeks", "model"]
    old = pd.read_csv(SAVED / "scores.csv", dtype={"scope": str}).query("scope == '2019' and model in @fr.MODELS")
    out = [same_table("2019 Brier scores and skill", scores[scores["threshold_mm"] == mm], old[old["threshold_mm"] == mm], keys, [*fr.COUNTS, "brier", *skills])
           for mm, skills in ((fr.MAIN, fr.SKILLS), (fr.SECOND, []))]
    past = pd.read_csv(SAVED / "differences.csv", dtype={"scope": str}).query("scope == '2019' and threshold_mm == 64.5 and model_a == @fr.MAIN_MODEL and model_b in ['climatology', 'corrected forecast']")
    long = pd.concat([past.assign(reference=past["model_b"], block_weeks=w, brier_difference=past["brier_a_minus_b"], low=past[f"brier_low_{w}w"], high=past[f"brier_high_{w}w"])
                      for w in fr.BLOCK_WEEKS])[["scope", "record", "reference", "block_weeks", "brier_difference", "low", "high"]]
    out.append(same_table("2019 Brier differences and intervals", changes, long, ["scope", "record", "reference", "block_weeks"], ["brier_difference", "low", "high"]))
    main = seen.query("model == @fr.MAIN_MODEL and threshold_mm == 64.5")
    signal = main.assign(rule=fr.SIGNAL, alert=main["chance"] >= fr.LEVELS[fr.SIGNAL])
    rules = pd.read_csv(SAVED / "alert_scores.csv", dtype={"scope": str})
    wanted = rules[(rules["scope"] == "2019") & (rules["threshold_mm"] == fr.MAIN) & (rules["rule"] == rule_name(fr.MAIN_MODEL, "equal", MAIN_TARGET))].assign(rule=fr.SIGNAL)
    return [*out, compare_rules("2019 Signal scores and intervals", fr.rule_scores(signal, scope), wanted)]


def compare_rules(name: str, made: pd.DataFrame, saved: pd.DataFrame) -> dict:
    keys = ["scope", "record", "rule"]
    columns = [c for c in made.select_dtypes("number") if c in saved]
    return same_table(name, made, saved[[*keys, *columns]], keys, columns)


def rehearse_strong() -> dict:
    """Strong signal scoring on 2006-2009, with the yearly levels used there."""
    rows = strong_rows(load_development_rows()[0]).query("threshold_mm == 64.5 and model == @fr.MAIN_MODEL")
    names = {OLD_SIGNAL: fr.SIGNAL, LIMITED: fr.STRONG}
    alerts = all_signals(rows)[0]
    alerts = alerts[alerts["rule"].isin(names)].assign(rule=lambda d: d["rule"].map(names))
    saved = pd.read_csv(REPORTS / "strong_signal_scores.csv").query("scope == '2006-2009' and rule in @names").assign(rule=lambda d: d["rule"].map(names))
    return compare_rules("2006-2009 Signal and Strong signal scores", fr.rule_scores(alerts, [("2006-2009", lambda r: r["evaluate"] > 0)]), saved)


def rehearse_dates(cells: pd.DataFrame) -> dict:
    """The date check on 2006-2009 must give the shift test of Phase 3 again."""
    years = [y for y in DEV_YEARS if y >= 2006]
    daily = pd.read_parquet(ROOT / "data" / "interim" / "district_daily_both.parquet", filters=[("state", "==", "Kerala")])
    made = fr.date_check([load_year_file(y) for y in years], daily[daily["imd_label"].dt.year.isin(DEV_YEARS)], cells)
    old = pd.read_csv(REPORTS / "gefs_shift_test_2006_2009.csv").set_index("series").filter(like="Kerala, IMD, lead 2", axis=0)
    gap = float(np.abs(made.filter(like="shift ").to_numpy(float) - old[["-2", "-1", "0", "1", "2"]].to_numpy()).max())
    return {"check": "2006-2009 date check", "compared": made.filter(like="shift ").size, "largest_gap": gap, "same": len(made) == len(old) == 5 and gap < 1e-5 and made["shift_0_highest"].all()}


def rehearse() -> int:
    print("REHEARSAL on saved pre-2020 results. Nothing after 2019 is read.", flush=True)
    here, joined = saved_rows()
    cells = kerala_cells()
    models = fr.fit_frozen(joined[joined["year"].isin(fr.FROZEN.train)], pd.read_csv(SAVED / "fits.csv"))
    lock = LOCK.read_text(encoding="utf-8")
    values = {"check": "frozen values: script, lock file and saved results", "compared": 3, "largest_gap": 0, "same": frozen_values_match(lock)}
    checks = pd.concat([reproduction(models, joined), pd.DataFrame([values, rehearse_table(cells, here, joined), *rehearse_scores(here), rehearse_strong(), rehearse_dates(cells)])], ignore_index=True)
    checks.to_csv(REHEARSAL_FILE, index=False)
    print(checks.to_string(index=False))
    print("REHEARSAL PASSED" if checks["same"].all() else "REHEARSAL FAILED")
    return int(not checks["same"].all())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--unlock", metavar="PHRASE")
    choice.add_argument("--input-shift", action="store_true")
    args = parser.parse_args()
    if args.unlock is not None:
        return real_test(args.unlock)
    return input_shift() if args.input_shift else rehearse()


if __name__ == "__main__":
    raise SystemExit(main())
