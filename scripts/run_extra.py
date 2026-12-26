"""The one planned extra comparison: "neither" with and without moisture, CAPE and 850 hPa wind.

    python scripts/run_extra.py      (run build_extra.py first)

It runs once. The rule in docs/DECISIONS.md was written before any result: add the features only if they
clearly improve the Brier score against IMD at 64.5 mm and are not clearly worse against IMERG.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pandas as pd
from audit_baselines import SHUFFLES, VANISHED, shuffled, skill, spoiled
from audit_table import verdict
from build_extra import FEATURES_FILE
from run_baselines import LIMITS
from run_baselines import PREDICTIONS as BASELINES
from run_borrowing import KEY, PREDICTIONS, join, make_jobs, run_jobs
from score_baselines import NOTE, REPORTS, SCOPES
from score_borrowing import against

from kerala_rain.baselines import (
    CLIMATOLOGY,
    CORRECTED,
    LIGHTGBM,
    load_development_rows,
)
from kerala_rain.borrowing import NEITHER, VERSIONS, put_in_order
from kerala_rain.extra_fields import EXTRA_FEATURES, EXTRA_GAPS, join_features
from kerala_rain.model_table import TAGS
from kerala_rain.observations import ROOT
from kerala_rain.scoring import (
    Scope,
    add_alerts,
    add_events,
    misses_by_agreement,
    score_all,
)
from kerala_rain.splits import DEV_YEARS, Split, development_splits

WITH_EXTRA = "with moisture and wind"
BEFORE = "neither before the date was dropped"
OUT = ROOT / "data" / "interim" / "extra_predictions.parquet"
DECISION = REPORTS / "extra_decision.csv"
MAIN = LIMITS[0]
SAME = 1e-9


def jobs_for(table: pd.DataFrame, splits: Sequence[Split], limits: Sequence[float], extra: Sequence[str]) -> list:
    version = replace(VERSIONS[0], name=WITH_EXTRA if extra else NEITHER)
    return [job for job in make_jobs(table, splits, limits, [version], extra) if job[3] == LIGHTGBM]


def decide(imd_high: float, imerg_low: float) -> bool:
    """The rule in docs/DECISIONS.md. Intervals are for (with the features) minus (without); below 0 is better."""
    return imd_high < 0 and not imerg_low > 0


def compare(predictions: pd.DataFrame, table: pd.DataFrame, splits: list[Split], scopes: list[Scope]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(scores, differences from 'neither', misses by record). Every model must cover the same rows."""
    rows, _ = add_alerts(add_events(predictions, table, splits))
    rows = rows[rows["role"] == "evaluate"].reset_index(drop=True)
    scores, pairs = score_all(rows, scopes, (CLIMATOLOGY, CORRECTED))
    return scores, against(pairs, NEITHER), misses_by_agreement(rows)


def whole_days(table: pd.DataFrame, split: Split, dropped: pd.DataFrame) -> pd.DataFrame:
    """For the shuffle test only: years swap targets day by day, so a day lost in one training year goes from all of them."""
    return table[~(table["year"].isin(split.train) & table["season_day"].isin(dropped["season_day"]))].reset_index(drop=True)


def unchanged_where_expected(neither: pd.DataFrame, saved: pd.DataFrame, splits: Sequence[Split]) -> bool:
    """A split that does not train on a dropped date must give the saved predictions again."""
    both = neither.merge(saved, on=KEY, suffixes=("", "_saved"), validate="one_to_one")
    gap = both.assign(gap=np.abs(both["chance"] - both["chance_saved"])).groupby(["threshold_mm", "evaluate"])["gap"].max()
    print("Largest change in a 'neither' chance:\n" + gap.unstack().map("{:.1e}".format).to_string())
    lost = {d.year for d in EXTRA_GAPS}
    return len(both) == len(neither) and all(gap.xs(s.evaluate, level="evaluate").max() <= SAME for s in splits if not lost & set(s.train))


def audit(table: pd.DataFrame, real: pd.DataFrame, base: pd.DataFrame, made: dict[str, pd.DataFrame]) -> bool:
    usual = base[(base["model"] == CLIMATOLOGY) & (base["role"] == "evaluate") & (base["threshold_mm"] == MAIN)]
    main_rows = real[real["threshold_mm"] == MAIN]
    skills = {n: skill(p, table, usual)[WITH_EXTRA] for n, p in ({"real": main_rows} | made).items() if n != "spoiled"}
    pd.DataFrame([{"model": WITH_EXTRA, **skills}]).to_csv(REPORTS / "extra_leakage_tests.csv", index=False, float_format="%.6f")
    print("Brier skill over climatology, 64.5 mm, IMD:", {k: round(float(v), 4) for k, v in skills.items()})
    both = main_rows.merge(made["spoiled"], on=KEY, suffixes=("", "_spoiled"), validate="one_to_one")
    return all([
        verdict("4. Reversing later years' rain changes no prediction", len(both) == len(main_rows) and np.abs(both["chance_before_order"] - both["chance_spoiled"]).max() < 1e-12),
        verdict("5. No result past 2009", bool(real["year"].isin(DEV_YEARS).all())),
        verdict(f"7. Shuffled skill below {VANISHED}", max(v for k, v in skills.items() if k.startswith("shuffle")) < VANISHED),
        verdict("8. The canary makes the score jump", skills["canary"] > 0.9)])


def main() -> None:
    if DECISION.exists():
        raise SystemExit(f"STOP: this comparison has already been run once: {DECISION}")
    observed, _ = load_development_rows()  # every day: events and IMERG limits stay as in the borrowing runs
    table, dropped = join_features(observed, pd.read_parquet(FEATURES_FILE))
    print(f"Rows {len(table)} for both models; dropped {len(dropped)}, start dates {sorted(set(dropped['init_date'].dt.strftime('%Y-%m-%d')))}")
    splits, base = development_splits(), pd.read_parquet(BASELINES)
    canary = table.assign(canary=table[f"imd_event_{TAGS[MAIN]}"].astype(float))
    groups = {"neither": jobs_for(table, splits, LIMITS, ()), "real": jobs_for(table, splits, LIMITS, EXTRA_FEATURES),
              "spoiled": [j for s in splits for j in jobs_for(spoiled(table, s), [s], (MAIN,), EXTRA_FEATURES)],
              "canary": jobs_for(canary, splits, (MAIN,), (*EXTRA_FEATURES, "canary")),
              **{f"shuffle {t + 1}": [j for s in splits for j in jobs_for(shuffled(whole_days(table, s, dropped), s, t), [s], (MAIN,), EXTRA_FEATURES)] for t in range(SHUFFLES)}}
    names = [n for n, jobs in groups.items() for _ in jobs]
    done = run_jobs([j for jobs in groups.values() for j in jobs])
    made = {n: join([p for m, p in zip(names, done, strict=True) if m == n]) for n in groups}

    neither, real = (put_in_order(made[n][0]) for n in ("neither", "real"))
    saved = pd.read_parquet(PREDICTIONS).query("kind == @LIGHTGBM and model == @NEITHER")
    if not unchanged_where_expected(neither, saved, splits):
        raise SystemExit("STOP: 'neither' changed in a split that does not train on the dropped date")
    if not audit(table, real, base, {n: m[0] for n, m in made.items() if n not in ("neither", "real")}):
        raise SystemExit("STOP: a leakage check failed")
    predictions = pd.concat([neither, real, saved.assign(model=BEFORE), base[base["model"].isin([CLIMATOLOGY, CORRECTED])]], ignore_index=True)
    scores, changes, agreed = compare(predictions, observed, splits, SCOPES)

    whole = changes[(changes["scope"] == SCOPES[0][0]) & (changes["threshold_mm"] == MAIN) & (changes["model_a"] == WITH_EXTRA)].set_index("record")
    add = decide(whole.loc["IMD", "brier_high"], whole.loc["IMERG", "brier_low"])
    for name, data in {"scores": scores, "differences": changes, "misses_by_agreement": agreed, "fits": made["real"][1]}.items():
        data.assign(evidence=data["threshold_mm"].map(NOTE)).to_csv(REPORTS / f"extra_{name}.csv", index=False, float_format="%.6f")
    predictions.to_parquet(OUT, index=False)
    whole.reset_index().assign(add_features=add).to_csv(DECISION, index=False, float_format="%.6f")
    print(scores[scores["scope"] == SCOPES[0][0]].set_index(["threshold_mm", "record", "model"])[
        ["events", "episodes", "brier", "skill_vs_climatology", "average_precision", "miss_rate", "false_alarm_ratio", "alerts_per_district_season"]].round(4).to_string())
    print(changes[changes["model_a"].isin([WITH_EXTRA, BEFORE])][["model_a", "threshold_mm", "scope", "record", "brier_a_minus_b", "brier_low", "brier_high", "brier_verdict", "ap_verdict"]].round(5).to_string(index=False))
    print(f"\nRULE: add the features? {'YES' if add else 'NO'}")


if __name__ == "__main__":
    main()
