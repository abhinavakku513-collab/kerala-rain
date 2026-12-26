"""The one final test, 2010-2019, exactly as docs/TEST_LOCK.md plans it. By default it only rehearses on 2006-2009.

    python scripts/final_test.py                                      rehearsal on 2006-2009; must give the saved results again
    python scripts/final_test.py --unlock "unlock the test"           the real test, once (Phase 8, started by the owner)
    python scripts/final_test.py --unlock "unlock the test" --into D  reproducibility check: same run into folder D, compared with the first

This is the only script allowed to unlock 2010-2019.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from audit_borrowing import without_550
from build_extra import FEATURES_FILE, FEATURES_TEST
from check_two_week import side_by_side
from choose_alerts import (
    EVERY_DAY,
    MAIN_TARGET,
    RAW_RULE,
    TARGETS,
    all_rules,
    half_rule,
    judge,
    rule_name,
    score_everything,
)
from draw_alerts import draw_tradeoff, draw_value
from run_baselines import LIMITS, WORKERS
from run_extra import WITH_EXTRA
from score_baselines import (
    COST_LOSS,
    NOTE,
    SCOPES,
    STYLE,
    counts_204,
    draw_curves,
    draw_reliability,
    reliability_table,
    value_table,
)
from score_borrowing import against

from kerala_rain.alert_rules import BLOCK_WEEKS, value_by_cost
from kerala_rain.baselines import (
    CLIMATOLOGY,
    CORRECTED,
    LIGHTGBM,
    MODELS,
    load_rows,
    run_split,
)
from kerala_rain.borrowing import NEITHER, Version, put_in_order, run_trust
from kerala_rain.extra_fields import EXTRA_FEATURES, EXTRA_GAPS, join_features
from kerala_rain.model_table import TABLE_FILE
from kerala_rain.observations import ROOT
from kerala_rain.scoring import (
    Scope,
    add_alerts,
    add_events,
    misses_by_agreement,
    score_all,
)
from kerala_rain.splits import (
    DEV_YEARS,
    TEST_YEARS,
    Split,
    development_splits,
    test_splits,
)

REPORTS, INTERIM, LOCK = ROOT / "reports", ROOT / "data" / "interim", ROOT / "docs" / "TEST_LOCK.md"
FINAL, REHEARSAL = REPORTS / "final", INTERIM / "rehearsal"
PHRASE = "unlock the test"
CODE = ("src", "scripts", "tests", "pyproject.toml", "requirements-lock.txt")
MINE, BORROW, BORROW_550 = WITH_EXTRA, "B tau 1", "B tau 1 without the 550 mm value"
SHOWN = (CLIMATOLOGY, CORRECTED, NEITHER, MINE)
PAIRS = {(MINE, CORRECTED): "main", (MINE, CLIMATOLOGY): "main", (MINE, NEITHER): "secondary: extra fields", (BORROW, NEITHER): "secondary: borrowing",
         (BORROW_550, NEITHER): "secondary: borrowing", (BORROW_550, BORROW): "secondary: the 550 mm value"}
TEST_SCOPES: list[Scope] = [("2010-2019", lambda r: r["evaluate"] > 0), *((str(y), lambda r, y=y: r["evaluate"] == y) for y in TEST_YEARS),
                            ("without 2018 and 2019", lambda r: ~r["evaluate"].isin([2018, 2019])), ("2013-2019", lambda r: r["evaluate"] >= 2013)]
KEY = ["threshold_mm", "evaluate", "target_label", "district"]
SAME = 1e-9


@dataclass(frozen=True)
class Plan:
    splits: list[Split]
    scopes: list[Scope]
    folder: Path
    unlocked: bool = False

    @property
    def years(self) -> list[int]:
        return sorted({y for s in self.splits for y in (*s.train, *s.calibrate, s.evaluate)})


# ---- may the test run? ----

def git(*args: str) -> tuple[int, str]:
    done = subprocess.run(["git", *args], check=False, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    return done.returncode, done.stdout.strip()


def lock_commit(text: str) -> str | None:
    found = re.search(r"^\| Commit ID \|\s*`?([0-9a-f]{7,40})`?\s*\|", text, re.MULTILINE)
    return found.group(1) if found else None


def reasons_to_refuse(phrase: str, lock: str, code_unchanged: bool, features_ready: bool, already_run: bool, repeat: bool) -> list[str]:
    """Everything that must be put right before 2010-2019 may be opened. Empty means go."""
    out = []
    if phrase != PHRASE:
        out.append(f'the phrase must be exactly "{PHRASE}"')
    if re.search(r"\bDRAFT\b", lock):
        out.append("docs/TEST_LOCK.md still says DRAFT")
    if lock_commit(lock) is None:
        out.append("docs/TEST_LOCK.md has no commit ID")
    elif not code_unchanged:
        out.append("the code differs from the commit in docs/TEST_LOCK.md, or has files that are not committed")
    if not features_ready:
        out.append("the 2010-2019 extra fields are not built: get_extra.py --test-years, then build_extra.py --test-years")
    if already_run and not repeat:
        out.append("the test has already been run; it runs once")
    if repeat and not already_run:
        out.append("--into repeats a finished test, and there is none")
    return out


def open_test(phrase: str, into: Path | None) -> Plan:
    lock = LOCK.read_text(encoding="utf-8")
    commit = lock_commit(lock)
    unchanged = commit is not None and git("diff", "--quiet", commit, "--", *CODE)[0] == 0 and git("status", "--porcelain", "--", *CODE) == (0, "")
    refused = reasons_to_refuse(phrase, lock, unchanged, FEATURES_TEST.exists(), (FINAL / "started.txt").exists(), into is not None)
    if into is not None and into.resolve() == FINAL.resolve():
        refused.append("--into must be another folder")
    if refused:
        raise SystemExit("REFUSED, the test stays locked:\n- " + "\n- ".join(refused))
    return Plan(test_splits(unlocked=True), TEST_SCOPES, into or FINAL, unlocked=True)


# ---- fitting ----

def in_parallel(work, jobs: Sequence[tuple]) -> list:
    with ProcessPoolExecutor(WORKERS) as pool:
        return list(pool.map(work, jobs))


def fit_baseline(job: tuple) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    table, split, limit, name, unlocked = job
    return run_split(table, split, limit, name, unlocked=unlocked)


def fit_version(job: tuple) -> tuple[pd.DataFrame, pd.DataFrame]:
    table, split, limit, setting, version, label, extra, unlocked = job
    made, log = run_trust(table, split, limit, LIGHTGBM, setting, [version], extra, unlocked=unlocked)
    return made.assign(model=label), log.assign(model=label)


def choose_settings(kerala: pd.DataFrame, splits: Sequence[Split], unlocked: bool) -> tuple[dict[tuple[int, float], str], pd.DataFrame]:
    """The LightGBM setting of each split and limit, by the Phase 5 rule: Kerala alone, no extra fields, and every date
    with a rain forecast, also a date that only lacks an extra field. Phases 6 and 7 chose it this way too."""
    done = in_parallel(fit_baseline, [(kerala, s, mm, LIGHTGBM, unlocked) for s in sorted(splits, key=lambda s: -s.evaluate) for mm in LIMITS])
    chosen = {(log["evaluate"], log["threshold_mm"]): log["setting"] for _, log, _ in done}
    if not all(chosen.values()):
        raise SystemExit("STOP: LightGBM fell back to climatology, which the lock file does not expect")
    return chosen, pd.concat([scores for _, _, scores in done], ignore_index=True)


def fit_any(job: tuple) -> tuple[pd.DataFrame, pd.DataFrame]:
    work, *rest = job
    if work == "version":
        return fit_version(tuple(rest))
    made, log, _ = fit_baseline(tuple(rest))
    return made, pd.DataFrame([log])


def fit_all(rows: pd.DataFrame, joined: pd.DataFrame | None, setting: dict[tuple[int, float], str], splits: Sequence[Split], unlocked: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(predictions, fit log). `rows` holds 33 districts; `joined` is Kerala with the extra fields. All LightGBM versions share `setting`."""
    kerala = rows[rows["state"] == "Kerala"].reset_index(drop=True)
    versions = [(rows, Version(BORROW, tau=1.0), BORROW, ()), (without_550(rows), Version(BORROW, tau=1.0), BORROW_550, ()), (kerala, Version(NEITHER), NEITHER, ())]
    if joined is not None:
        versions.append((joined, Version(NEITHER), MINE, EXTRA_FEATURES))
    pairs = [(s, mm) for s in sorted(splits, key=lambda s: -s.evaluate) for mm in LIMITS]
    jobs = [("version", t, s, mm, setting[s.evaluate, mm], v, label, extra, unlocked) for t, v, label, extra in versions for s, mm in pairs]
    jobs += [("baseline", kerala, s, mm, m, unlocked) for m in MODELS if m != LIGHTGBM for s, mm in pairs]
    done = in_parallel(fit_any, jobs)
    ours = put_in_order(pd.concat([p for (kind, *_), (p, _) in zip(jobs, done, strict=True) if kind == "version"], ignore_index=True)).drop(columns="kind")
    predictions = pd.concat([*(p for (kind, *_), (p, _) in zip(jobs, done, strict=True) if kind == "baseline"), ours], ignore_index=True)
    sizes = predictions.groupby(["threshold_mm", "evaluate", "role", "model"]).size().unstack()
    if sizes.isna().any().any() or (sizes.nunique(axis=1) != 1).any():
        raise SystemExit("STOP: the models did not run on the same rows")
    return predictions, pd.concat([log for _, log in done], ignore_index=True).sort_values(["threshold_mm", "model", "evaluate"], ignore_index=True)


def without_gaps(rows: pd.DataFrame) -> pd.DataFrame:
    return rows[~rows["init_date"].dt.date.isin(EXTRA_GAPS)].reset_index(drop=True)


# ---- scoring, only what the lock file lists ----

def score_job(job: tuple) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, scope, weeks = job
    scores, pairs = score_all(rows, [(scope, lambda r: r["evaluate"] > 0)], (CLIMATOLOGY, CORRECTED), weeks)
    return scores.assign(block_weeks=weeks), pairs.assign(block_weeks=weeks)


def planned(pairs: pd.DataFrame) -> pd.DataFrame:
    """The planned comparisons only, as first minus second, with both intervals and the verdict of the wider one."""
    turned = pd.concat([against(pairs, b).query("model_a == @a") for a, b in PAIRS], ignore_index=True)
    return side_by_side(turned.assign(comparison=[PAIRS[p] for p in zip(turned["model_a"], turned["model_b"], strict=True)]))


def alert_pairs() -> list[tuple[str, str]]:
    main = rule_name(MINE, "equal", MAIN_TARGET)
    return [(rule_name(MINE, "equal", t), main) for t in TARGETS if t != MAIN_TARGET] + [(rule_name(MINE, "recency", MAIN_TARGET), main)] + [
        (main, other) for other in (rule_name(NEITHER, "equal", MAIN_TARGET), rule_name(CORRECTED, "equal", MAIN_TARGET), half_rule(MINE), RAW_RULE, EVERY_DAY)]


def best_by_record(scores: pd.DataFrame) -> pd.DataFrame:
    """SPEC question 2: which model has the lowest Brier score against each record?"""
    one = scores[(scores["block_weeks"] == 1) & (scores["model"] != BORROW_550)]
    best = one.loc[one.groupby(["threshold_mm", "scope", "record"])["brier"].idxmin()]
    out = best.pivot(index=["threshold_mm", "scope"], columns="record", values="model").reset_index()
    return out.assign(same_best=out["IMD"] == out["IMERG"])


def score_plan(predictions: pd.DataFrame, observed: pd.DataFrame, plan: Plan) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """(tables, every prediction with its alert and what each record showed)."""
    seen = add_events(predictions, observed, plan.splits)
    marked, levels = add_alerts(seen)
    now = marked[marked["role"] == "evaluate"].reset_index(drop=True)
    jobs = [(part[pick(part)], scope, w) for _, part in now.groupby("threshold_mm") for scope, pick in plan.scopes for w in BLOCK_WEEKS]
    scores, pairs = (pd.concat(p, ignore_index=True) for p in zip(*in_parallel(score_job, jobs), strict=True))
    three = seen[seen["model"].isin([MINE, NEITHER, CORRECTED])]
    alerts, rule_levels = all_rules(three, observed)
    rule_scores, rule_changes = score_everything(alerts, rule_levels, plan.scopes, alert_pairs())
    unfair = now.loc[now["imerg"].isna(), ["threshold_mm", "evaluate", "district"]].drop_duplicates()
    values = pd.concat([value_by_cost(g, COST_LOSS).assign(threshold_mm=mm) for mm, g in alerts.groupby("threshold_mm")], ignore_index=True)
    tables = {"scores": scores, "differences": planned(pairs), "best_by_record": best_by_record(scores), "levels_10": levels,
              "misses_by_agreement": misses_by_agreement(now), "reliability": reliability_table(now, SHOWN), "value_by_chance": value_table(now, SHOWN),
              "alert_levels": rule_levels, "alert_scores": rule_scores, "alert_targets": judge(rule_scores, rule_levels), "alert_differences": rule_changes,
              "alert_misses_by_agreement": misses_by_agreement(alerts.rename(columns={"rule": "model"})).rename(columns={"model": "rule"}),
              "alert_relative_value": values, "imerg_left_out": unfair, "counts_204": counts_204(observed, tuple(s.evaluate for s in plan.splits))}
    return tables, marked


def draw(tables: dict[str, pd.DataFrame], rows: pd.DataFrame, plan: Plan) -> None:
    STYLE.update({NEITHER: ("#00b894", "--"), MINE: ("#f47230", "-")})
    period, now = plan.scopes[0][0], rows[rows["role"] == "evaluate"]
    for limit in NOTE:
        draw_reliability(tables["reliability"], limit, SHOWN, "final", period, plan.folder)
        draw_curves(now, tables["value_by_chance"], limit, SHOWN, "final", "Final models", period, plan.folder)
    draw_tradeoff(tables["alert_targets"], tables["alert_scores"], period, plan.folder)
    draw_value(tables["alert_relative_value"], period, plan.folder)


# ---- one run ----

def run(plan: Plan) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], pd.DataFrame]:
    observed, dropped = load_rows(plan.years, helpers=True, unlocked=plan.unlocked)
    rows = without_gaps(observed)
    here = observed[observed["state"] == "Kerala"].reset_index(drop=True)
    features = pd.concat([pd.read_parquet(f) for f in ((FEATURES_FILE, FEATURES_TEST) if plan.unlocked else (FEATURES_FILE,))], ignore_index=True)
    joined, gone = join_features(here, features)
    print(f"{plan.years[0]}-{plan.years[-1]}: {len(rows)} rows for 33 districts, {len(joined)} for Kerala. Left out: {len(dropped)} rows without the previous day's "
          f"forecast, {len(gone)} Kerala rows on {sorted(set(gone['init_date'].dt.strftime('%Y-%m-%d')))} (source gap)", flush=True)
    chosen, settings = choose_settings(here, plan.splits, plan.unlocked)
    predictions, fits = fit_all(rows, joined, chosen, plan.splits, plan.unlocked)
    predictions.to_parquet(plan.folder / "raw_predictions.parquet", index=False)  # safe before any score is worked out
    tables, marked = score_plan(predictions, here, plan)
    tables |= {"fits": fits, "settings": settings}
    kept = ["init_date", "target_label", "state", "district", "year", "evaluate", "role", "threshold_mm", "model", "chance", "chance_uncalibrated", "alert", "imd_max_mm", "imerg_max_mm", "imd", "imerg"]
    marked[kept].to_parquet(plan.folder / "predictions.parquet", index=False)
    for name, data in tables.items():
        if "threshold_mm" in data:
            data = data.assign(evidence=data["threshold_mm"].map({**NOTE, 204.5: "counts only"}))
        data.to_csv(plan.folder / f"{name}.csv", index=False, float_format="%.6f")
    draw(tables, marked, plan)
    inputs = [TABLE_FILE, FEATURES_FILE, *([FEATURES_TEST] if plan.unlocked else [])]
    info = {"commit": git("rev-parse", "HEAD")[1], "years": [s.evaluate for s in plan.splits], "inputs_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs}}
    (plan.folder / "run_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return predictions, tables, observed


def largest_gap(made: pd.DataFrame, saved: pd.DataFrame, column: str = "chance") -> tuple[int, float]:
    both = made.merge(saved[["model", *KEY, column]], on=["model", *KEY], suffixes=("", "_saved"), validate="one_to_one")
    if len(both) != len(made):
        return len(both), np.inf
    return len(both), float(np.abs(both[column] - both[f"{column}_saved"]).max())


# ---- rehearsal: the saved 2006-2009 results must come back ----

def same_table(name: str, made: pd.DataFrame, saved: pd.DataFrame, keys: list[str], columns: list[str]) -> dict:
    """Every number of `saved` that both tables hold, compared at the 6 decimals that were saved."""
    both = made.merge(saved, on=keys, suffixes=("", "_saved"), validate="one_to_one")
    gaps = [np.nanmax(np.abs(both[c].astype(float) - both[f"{c}_saved"].astype(float)).fillna(0)) for c in columns]
    blank = any((both[c].isna() != both[f"{c}_saved"].isna()).any() for c in columns)
    return {"check": name, "compared": len(both) * len(columns), "largest_gap": max(gaps), "same": len(both) == len(saved) > 0 and not blank and max(gaps) < 1e-6}


def rehearse_checks(predictions: pd.DataFrame, tables: dict[str, pd.DataFrame], observed: pd.DataFrame, plan: Plan) -> pd.DataFrame:
    base, borrow, extra = (pd.read_parquet(INTERIM / f"{n}_predictions.parquet") for n in ("baseline", "borrowing", "extra"))
    borrow = borrow[borrow["kind"] == LIGHTGBM]
    old = pd.concat([base[base["model"] != LIGHTGBM], borrow[borrow["model"].isin([NEITHER, BORROW])]], ignore_index=True)
    out = []

    def add(name: str, made: pd.DataFrame, saved: pd.DataFrame) -> None:
        n, gap = largest_gap(made, saved)
        out.append({"check": name, "compared": n, "largest_gap": gap, "same": n > 0 and gap <= SAME})

    for model in (MINE, NEITHER):
        add(f"{model}: chances of Phase 6", predictions[predictions["model"] == model], extra)
    touched = [s for s in plan.splits if {d.year for d in EXTRA_GAPS} & set(s.train)]
    clear = predictions[~predictions["evaluate"].isin([s.evaluate for s in touched]) & predictions["model"].isin(old["model"].unique())]
    add("baselines and tau 1, splits that never trained on the gap date", clear, old)
    picked = tables["settings"].query("chosen").set_index(["evaluate", "threshold_mm"])["setting"].sort_index()
    again, _ = fit_all(observed, None, picked.to_dict(), touched, False)  # the date put back, as in Phases 5 and 6
    add("baselines and tau 1, other splits, with the gap date put back", again[again["model"].isin(old["model"].unique())], old)
    one = predictions[predictions["model"] == BORROW_550].assign(model=BORROW)
    add("tau 1 with and without the 550 mm value (identical before 2011)", one, predictions[predictions["model"] == BORROW])

    fits = pd.read_csv(REPORTS / "baseline_fits.csv").query("model == @LIGHTGBM").set_index(["evaluate", "threshold_mm"])["setting"].sort_index()
    out.append({"check": "LightGBM settings of Phase 5", "compared": len(picked), "largest_gap": int((picked != fits).sum()), "same": picked.equals(fits)})

    keys, wanted = ["threshold_mm", "scope", "record", "model"], ["brier", "average_precision", "miss_rate", "false_alarm_ratio", "csi", "miss_rate_by_episode", "events", "episodes"]
    saved = pd.read_csv(REPORTS / "extra_scores.csv").query("model in [@MINE, @NEITHER]")
    out.append(same_table("scores of Phase 6", tables["scores"].query("block_weeks == 1"), saved, keys, wanted))
    week = pd.read_csv(REPORTS / "two_week_check.csv").query("model_a == @MINE and model_b == @NEITHER")
    columns = ["brier_a_minus_b", *(f"{n}_{e}_{w}w" for n in ("brier", "ap") for e in ("low", "high") for w in BLOCK_WEEKS)]
    out.append(same_table("1-week and 2-week intervals", tables["differences"], week, ["threshold_mm", "scope", "record", "model_a", "model_b"], columns))
    rename = {f"{LIGHTGBM}, ": f"{NEITHER}, "}
    for name, keys in {"alert_levels": ["threshold_mm", "evaluate", "rule"], "alert_scores": ["threshold_mm", "scope", "record", "rule"], "alert_differences": ["threshold_mm", "scope", "record", "rule_a", "rule_b"]}.items():
        saved = pd.read_csv(REPORTS / f"{name}.csv")
        rules = [k for k in keys if k.startswith("rule")]
        for k in rules:
            saved[k] = saved[k].replace(rename, regex=True)
            saved = saved[~saved[k].str.startswith(CORRECTED)]  # its fits differ slightly without the gap date, see above
        if name == "alert_differences":
            asked = set(alert_pairs())
            saved = saved[[p in asked for p in zip(saved["rule_a"], saved["rule_b"], strict=True)]]
        numbers = [c for c in saved.select_dtypes("number") if c not in keys]
        made = tables[name].replace({"alert_level": {-np.inf: np.nan}})
        out.append(same_table(f"{name} of Phase 7", made, saved.replace({"alert_level": {-np.inf: np.nan}}), keys, numbers))
    return pd.DataFrame(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--unlock", metavar="PHRASE")
    parser.add_argument("--into", type=Path)
    args = parser.parse_args()
    if args.unlock is None:
        if args.into:
            parser.error("--into needs --unlock")
        plan = Plan(development_splits(), SCOPES, REHEARSAL)
        print("REHEARSAL on 2006-2009. The test years stay locked.")
        plan.folder.mkdir(parents=True, exist_ok=True)
        predictions, tables, observed = run(plan)
        if not set(predictions["year"]) <= set(DEV_YEARS):
            raise SystemExit("STOP: a locked year was used")
        checks = rehearse_checks(predictions, tables, observed, plan)
        checks.to_csv(REPORTS / "final_rehearsal.csv", index=False)
        print(checks.to_string(index=False))
        print("REHEARSAL PASSED" if checks["same"].all() else "REHEARSAL FAILED")
        return int(not checks["same"].all())
    plan = open_test(args.unlock, args.into)
    plan.folder.mkdir(parents=True, exist_ok=True)
    (plan.folder / "started.txt").write_text(f"started {pd.Timestamp.now():%Y-%m-%d %H:%M}, commit {git('rev-parse', 'HEAD')[1]}\n", encoding="utf-8")
    predictions, _, _ = run(plan)
    if args.into:
        n, gap = largest_gap(predictions, pd.read_parquet(FINAL / "raw_predictions.parquet"))
        print(f"Reproducibility: {n} predictions compared, largest difference {gap}. {'SAME' if gap == 0 else 'DIFFERENT: find out why'}")
        return int(gap != 0)
    print(f"The test has been run once. Tables, charts and predictions: {plan.folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
