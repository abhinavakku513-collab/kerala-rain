"""The frozen 2019 system on new years: models, date check, tables, scores and verdicts.

docs/TEST_LOCK_2021_2025.md fixes every choice here. Nothing is fitted on any year after 2015.
Functions that put a forecast beside observed rain refuse 2020 and later unless `opened` is given.
Only scripts/final_test_2021_2025.py may give it, after the owner's unlock.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .alert_rules import BLOCK_WEEKS, score_rules, wider
from .baselines import (
    CLIMATOLOGY,
    CORRECTED,
    LIGHTGBM,
    RAW,
    Climatology,
    CorrectedForecast,
    RawForecast,
    log_odds,
)
from .borrowing import fit_version, put_in_order
from .config import MAIN_LEAD, SEASON_MONTHS, THRESHOLDS_MM
from .episodes import label_episodes
from .extra_fields import EXTRA_FEATURES
from .imerg import IMERG_DIR, add_imerg, load_month, to_imd_cells
from .metrics import reliability
from .model_table import (
    COLUMNS,
    LAG_LEAD,
    build_table,
    district_masks,
    forecast_features,
)
from .observations import IMD_DIR, district_daily, load_year
from .scoring import (
    Scope,
    add_events,
    misses_by_agreement,
    record_views,
    score_group,
)
from .split_features import PLACE
from .splits import split_for
from .windows import lagged_sources

NEW_YEARS = tuple(range(2021, 2026))
FROZEN = split_for(2019)               # trained on 2000-2015
MAIN_MODEL = "with moisture and wind"  # its name in reports/final
MODELS = (CLIMATOLOGY, RAW, CORRECTED, MAIN_MODEL)
MAIN, SECOND, COUNTS_ONLY = THRESHOLDS_MM
SIGNAL, STRONG = "Signal", "Strong signal"
LEVELS = {SIGNAL: 0.015822, STRONG: 0.298479}
MISS_TARGET, FALSE_LIMIT = 0.10, 0.50
MIN_EPISODES = 10
WEAK_BIN = 20
SHIFTS = (-2, -1, 0, 1, 2)
LABEL = "extra test, operational forecasts"
CASE = ("Wayanad", pd.Timestamp(2024, 7, 30), pd.Timedelta(days=3))

Chance = Callable[[pd.DataFrame], np.ndarray]


def refuse_new_years(years: Iterable[int], opened: bool) -> None:
    late = sorted({int(y) for y in years if y > 2019})
    if late and not opened:
        raise PermissionError(f"forecasts and observed rain of {late} stay apart until the owner unlocks the test")
    if set(late) - set(NEW_YEARS):
        raise PermissionError(f"only 2021-2025 belongs to this test, not {late}")


# ---- the frozen models ----

def with_calibration(plain: Chance, intercept: float, slope: float) -> Chance:
    return lambda rows: 1 / (1 + np.exp(-(intercept + slope * log_odds(plain(rows))[:, 0])))


def fit_frozen(train: pd.DataFrame, fits: pd.DataFrame) -> dict[tuple[float, str], Chance]:
    """The 2019 versions of the four models, for both rain limits. Settings and calibration are read from `fits`, never worked out again."""
    if sorted(train["year"].unique()) != list(FROZEN.train) or set(train["state"]) != {"Kerala"}:
        raise ValueError("the frozen models train on Kerala rows of 2000-2015 only")
    saved = fits[fits["evaluate"] == FROZEN.evaluate].set_index(["threshold_mm", "model"])
    out: dict[tuple[float, str], Chance] = {}
    for mm in (MAIN, SECOND):
        out[mm, CLIMATOLOGY] = Climatology(mm).fit(train).predict
        out[mm, RAW] = RawForecast(mm).predict
        for name in (CORRECTED, MAIN_MODEL):
            log = saved.loc[(mm, name)]
            plain = CorrectedForecast(mm).fit(train).predict if name == CORRECTED else fit_version(train, FROZEN, mm, LIGHTGBM, log["setting"], 0, None, EXTRA_FEATURES)[0]
            out[mm, name] = with_calibration(plain, log["calibration_intercept"], log["calibration_slope"])
    return out


def predict(models: dict[tuple[float, str], Chance], rows: pd.DataFrame) -> pd.DataFrame:
    """One line per model, rain limit, district and day. `evaluate` names the frozen split; `year` is the real year."""
    keys = rows[["init_date", "target_label", "year", *PLACE]]
    made = pd.concat([keys.assign(role="evaluate", evaluate=FROZEN.evaluate, threshold_mm=mm, model=name, chance=chance(rows))
                      for (mm, name), chance in models.items()], ignore_index=True)
    ours = made["model"] == MAIN_MODEL  # last step: 115.6 mm never gets a higher chance than 64.5 mm
    ordered = put_in_order(made[ours].assign(kind=LIGHTGBM)).drop(columns=["kind", "chance_before_order"])
    return pd.concat([made[~ours], ordered], ignore_index=True)


# ---- observed rain and forecasts of the new years ----

def observed_daily(years: Sequence[int], cells: pd.DataFrame, opened: bool = False, imd: Path = IMD_DIR, imerg: Path = IMERG_DIR) -> pd.DataFrame:
    """District rain by both records. IMD covers whole years, IMERG June to September only (missing elsewhere)."""
    refuse_new_years(years, opened)
    parts = []
    for year in years:
        ours = district_daily(load_year(year, imd), cells)
        season = ours["imd_label"].dt.month.isin(SEASON_MONTHS)
        fine = xr.concat([load_month(year, m, imerg) for m in SEASON_MONTHS], dim="time")
        parts += [add_imerg(ours[season], district_daily(to_imd_cells(fine), cells)), ours[~season]]
    return pd.concat(parts, ignore_index=True).sort_values([*PLACE, "imd_label"], ignore_index=True)


def new_table(forecasts: Iterable[xr.Dataset], features: pd.DataFrame, daily: pd.DataFrame, cells: pd.DataFrame, terrain: pd.DataFrame,
              gaps: Iterable[date] = (), opened: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(complete rows, rows lost to a recorded gap). A start date that is lost takes both rain days it serves out of every model."""
    refuse_new_years(daily["imd_label"].dt.year.unique(), opened)
    table, dropped = build_table(forecasts, daily, cells, terrain)
    late = table[[c for c in COLUMNS if c.startswith(f"fc{LAG_LEAD}_")]].isna().any(axis=1)
    lost = pd.concat([dropped, table[late]], ignore_index=True)
    gaps = set(gaps)
    unknown = [d for d in lost["target_label"].dt.date.unique() if not gaps & {init for init, _ in lagged_sources(d)}]
    if unknown:
        raise ValueError(f"forecasts are missing for rain days without a recorded gap: {sorted(unknown)}")
    table = table[~late].merge(features, on=["init_date", *PLACE], how="left", validate="one_to_one")
    if table.isna().any().any():
        raise ValueError("a value is missing in a row that should be complete")
    return table, lost


# ---- the date check ----

def date_check(forecasts: Iterable[xr.Dataset], daily: pd.DataFrame, cells: pd.DataFrame, opened: bool = False) -> pd.DataFrame:
    """Kerala average forecast rain (lead 2) against IMD rain on labels 2 days before to 2 days after. The first row decides."""
    refuse_new_years(daily["imd_label"].dt.year.unique(), opened)
    kerala = cells[cells["state"] == "Kerala"]
    means = [district_daily(f["rain_mm"].sel(lead=MAIN_LEAD, drop=True).mean("member", skipna=False).rename(target_label="time"), kerala) for f in forecasts]
    forecast = pd.concat(means).groupby("imd_label")["rain_mean_mm"].apply(lambda v: v.mean(skipna=False)).sort_index()
    seen = daily[daily["state"] == "Kerala"].groupby("imd_label")["rain_mean_mm"].mean()
    years = sorted(forecast.index.year.unique())
    out = []
    for name, series in {f"{years[0]}-{years[-1]}": forecast, **{str(y): forecast[forecast.index.year == y] for y in years}}.items():
        row: dict[str, object] = {"years": name}
        for shift in SHIFTS:
            pair = pd.DataFrame({"a": series, "b": seen.reindex(series.index + pd.Timedelta(days=shift)).to_numpy()}).dropna()
            row[f"shift {shift:+d}" if shift else "shift 0"] = np.corrcoef(pair["a"], pair["b"])[0, 1]
        others = [v for k, v in row.items() if k.startswith("shift") and k != "shift 0"]
        out.append(row | {"rain_days": int(series.notna().sum()), "shift_0_highest": bool(row["shift 0"] > max(others))})  # NaN never passes
    return pd.DataFrame(out)


# ---- scores ----

def signals(main_rows: pd.DataFrame) -> pd.DataFrame:
    """Two lines per district and day: is Signal on, is Strong signal on?"""
    return pd.concat([main_rows.assign(rule=rule, alert=main_rows["chance"] >= level) for rule, level in LEVELS.items()], ignore_index=True)


def rule_scores(rules: pd.DataFrame, scopes: Sequence[Scope]) -> pd.DataFrame:
    """Miss rates, false alarms and signal days, for each scope and record, with 1-week and 2-week intervals."""
    parts = []
    for scope, pick in scopes:
        for record, column, view in record_views(rules[pick(rules)]):
            on = view[view["alert"]].groupby("rule")["target_label"].agg(lambda d: label_episodes(d).nunique())
            one = score_rules(view, column)[0]
            parts.append(one.assign(scope=scope, record=record, signal_episodes=one["rule"].map(on).fillna(0).astype(int)))
    return pd.concat(parts, ignore_index=True)


COUNTS = ["district_days", "events", "episodes", "event_rate"]
SKILLS = [f"skill_vs_{ref}{end}" for ref in ("climatology", "corrected") for end in ("", "_low", "_high")]


def brier_scores(rows: pd.DataFrame, scopes: Sequence[Scope]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(Brier score and skill of each model, main model minus each reference). 115.6 mm gets counts and Brier scores only."""
    scores, changes = [], []
    rows = rows.assign(alert=False)  # `score_group` also judges alerts; those columns are not kept
    for mm, by_limit in rows.groupby("threshold_mm"):
        for scope, pick in scopes:
            for record, column, view in record_views(by_limit[pick(by_limit)]):
                for weeks in BLOCK_WEEKS:
                    keys = {"threshold_mm": mm, "scope": scope, "record": record, "block_weeks": weeks}
                    one, pairs = score_group(view, column, (CLIMATOLOGY, CORRECTED), weeks)
                    scores += [keys | {k: s[k] for k in ("model", *COUNTS, "brier", *(SKILLS if mm == MAIN else ()))} for s in one]
                    if mm == MAIN:
                        changes += [keys | against_reference(p) for p in pairs if MAIN_MODEL in (p["model_a"], p["model_b"]) and {CLIMATOLOGY, CORRECTED} & {p["model_a"], p["model_b"]}]
    return pd.DataFrame(scores), pd.DataFrame(changes)


def against_reference(pair: dict) -> dict:
    """Main model minus reference, whichever way round the pair was stored. Below 0 favours the main model."""
    low, high, gap = pair["brier_low"], pair["brier_high"], pair["brier_a_minus_b"]
    if pair["model_a"] == MAIN_MODEL:
        return {"reference": pair["model_b"], "brier_difference": gap, "low": low, "high": high}
    return {"reference": pair["model_a"], "brier_difference": -gap, "low": -high, "high": -low}


def reliability_rows(main_rows: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame([{"record": record, **one} for record, column, view in record_views(main_rows) for one in reliability(view["chance"], view[column])])
    return out.assign(weak_evidence=out["count"] < WEAK_BIN)


def rain_counts(table: pd.DataFrame) -> pd.DataFrame:
    """204.5 mm: IMD counts only."""
    groups = [(f"{table['year'].min()}-{table['year'].max()}", table), *((str(y), g) for y, g in table.groupby("year"))]
    hits = [(name, g, g.loc[g["imd_max_mm"] >= COUNTS_ONLY, "target_label"]) for name, g in groups]
    return pd.DataFrame([{"threshold_mm": COUNTS_ONLY, "scope": name, "record": "IMD", "district_days": len(g), "events": len(d), "episodes": label_episodes(d).nunique()}
                         for name, g, d in hits])


def case_study(main_rows: pd.DataFrame) -> pd.DataFrame:
    """What the system showed for Wayanad around 30 July 2024. One case, not proof."""
    district, day, around = CASE
    rows = main_rows[(main_rows["district"] == district) & (main_rows["target_label"] - day).abs().le(around)].sort_values("target_label")
    shown = rows[["init_date", "target_label", "district", "chance", "imd_max_mm", "imerg_max_mm", "imerg_limit_mm", "imd", "imerg"]]
    return shown.assign(**{rule: rows["chance"] >= level for rule, level in LEVELS.items()})


# ---- verdicts, in the words of the lock file ----

def limit_verdict(measured: float, low: float, limit: float, episodes: int) -> str:
    """For A (miss rate) and B (false alarm ratio). `episodes` is the evidence that the lock file asks for."""
    if episodes < MIN_EPISODES:
        return "not enough evidence"
    if not np.isfinite([measured, low]).all():
        raise ValueError("no measured value although there is enough evidence")
    if measured <= limit:
        return "met"
    return "clearly missed" if low > limit else "above target, not clearly"


def skill_verdict(low: float, high: float) -> str:
    """For C, from the interval of the Brier difference, main model minus reference."""
    if not np.isfinite([low, high]).all():
        raise ValueError("the Brier difference has no interval")
    return "clearly better" if high < 0 else "clearly worse" if low > 0 else "no clear difference"


def sentence(row: dict) -> str:
    """One line for the report. A "met" whose interval passes the limit says so in the same sentence."""
    if not np.isfinite(row["measured"]):
        return f"{row['test']}, {row['record']}: {row['verdict']}, no value could be measured."
    ends = f"[{row['low']:.1%}, {row['high']:.1%}]"
    text = f"{row['test']}, {row['record']}: {row['verdict']}, {row['measured']:.1%} {ends}"
    if row["verdict"] == "met" and row["high"] > row["limit"]:
        text += f", but the interval goes past the {row['limit']:.0%} limit"
    return text + "."


def verdicts(rules: pd.DataFrame, scores: pd.DataFrame, changes: pd.DataFrame, scope: str) -> pd.DataFrame:
    """The main results, IMD first. No overall pass."""
    out = []
    for record in ("IMD", "IMERG"):
        seen = rules[(rules["scope"] == scope) & (rules["record"] == record)].set_index("rule")
        for test, rule, measure, limit, evidence in (("A. Signal, miss rate per episode", SIGNAL, "miss_rate_by_episode", MISS_TARGET, "episodes"),
                                                     ("B. Strong signal, false alarm ratio", STRONG, "false_alarm_ratio", FALSE_LIMIT, "signal_episodes")):
            one = seen.loc[rule]
            low, high = wider(one, measure)
            out.append({"test": test, "record": record, "measured": one[measure], "low": low, "high": high, "limit": limit,
                        "verdict": limit_verdict(one[measure], low, limit, one[evidence]), "events": one["events"], "episodes": one["episodes"],
                        "signal_episodes": one["signal_episodes"], "signal_days_per_district_season": one["alerts_per_district_season"],
                        "false_alarms_per_district_season": one["false_alarms_per_district_season"], "miss_rate_by_episode": one["miss_rate_by_episode"],
                        "plain_miss_rate": one["miss_rate"], "false_alarm_ratio": one["false_alarm_ratio"]})
        ours = scores[(scores["threshold_mm"] == MAIN) & (scores["scope"] == scope) & (scores["record"] == record) & (scores["model"] == MAIN_MODEL)].set_index("block_weeks")
        for reference, short in ((CLIMATOLOGY, "climatology"), (CORRECTED, "corrected")):
            both = changes[(changes["scope"] == scope) & (changes["record"] == record) & (changes["reference"] == reference)].set_index("block_weeks")
            weeks = (both["high"] - both["low"]).idxmax()
            gap, skill = both.loc[weeks], ours.loc[weeks]
            out.append({"test": f"C. Brier skill against {reference}", "record": record, "measured": skill[f"skill_vs_{short}"], "low": skill[f"skill_vs_{short}_low"],
                        "high": skill[f"skill_vs_{short}_high"], "limit": np.nan, "verdict": skill_verdict(gap["low"], gap["high"]), "events": skill["events"],
                        "episodes": skill["episodes"], "brier_difference": gap["brier_difference"], "brier_difference_low": gap["low"], "brier_difference_high": gap["high"]})
    return pd.DataFrame([row | {"sentence": sentence(row)} for row in out])


def score_everything(predictions: pd.DataFrame, history: pd.DataFrame, table: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """(every planned table, predictions with events). `history` supplies the 2000-2015 rain that sets the IMERG limits."""
    past = history[history["year"].isin(FROZEN.train)]
    seen = add_events(predictions, pd.concat([past, table], ignore_index=True), [FROZEN])
    years = sorted(table["year"].unique())
    whole = f"{years[0]}-{years[-1]}"
    scopes: list[Scope] = [(whole, lambda r: r["year"] > 0), *((str(y), lambda r, y=y: r["year"] == y) for y in years)]
    main = seen[(seen["model"] == MAIN_MODEL) & (seen["threshold_mm"] == MAIN)].reset_index(drop=True)
    rules = signals(main)
    by_rule = rule_scores(rules, scopes)
    scores, changes = brier_scores(seen, scopes)
    agreed = misses_by_agreement(rules.assign(model=rules["rule"])).rename(columns={"model": "rule"})
    unfair = seen.loc[seen["imerg"].isna(), ["threshold_mm", "district"]].drop_duplicates()
    tables = {"verdicts": verdicts(by_rule, scores, changes, whole), "signals": by_rule, "brier": scores, "brier_differences": changes, "misses_by_agreement": agreed,
              "reliability": reliability_rows(main), "counts_204": rain_counts(table), "imerg_left_out": unfair, "wayanad_2024": case_study(main)}
    return tables, seen


# ---- input shift: forecasts only, no observed rain ----

def forecast_only(season: xr.Dataset, cells: pd.DataFrame) -> pd.DataFrame:
    """The rain features of one season without reading any observed rain."""
    rain = season["rain_mm"].transpose("lead", "target_label", "member", "lat", "lon")
    parts = []
    for (state, district), group in cells.groupby(PLACE):
        masks = district_masks(group, season["lat"].values, season["lon"].values)
        made = {f"fc{lead}_{k}": v for lead in (MAIN_LEAD, LAG_LEAD) for k, v in forecast_features(rain.sel(lead=lead).values, masks).items()}
        parts.append(pd.DataFrame({"state": state, "district": district, "target_label": season["target_label"].values, **made}))
    return pd.concat(parts, ignore_index=True)


def shift_of_inputs(old: pd.DataFrame, new: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Each forecast feature in both periods. `moved_by_sd` is the change of the mean in units of the old spread."""
    def about(data: pd.DataFrame, tag: str) -> pd.DataFrame:
        d = data[list(columns)]
        return pd.DataFrame({f"{tag}_rows": d.notna().sum(), f"{tag}_mean": d.mean(), f"{tag}_sd": d.std(),
                             **{f"{tag}_p{q}": d.quantile(q / 100) for q in (5, 50, 95)}})
    out = about(old, "reforecast").join(about(new, "operational"))
    return out.assign(moved_by_sd=(out["operational_mean"] - out["reforecast_mean"]) / out["reforecast_sd"]).rename_axis("feature").reset_index()
