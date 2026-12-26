"""Leakage audit items 1, 3, 6 and 9 on the real model table, plus a check that learned values
change between splits (item 2). Development splits only. No model is fitted.

    python scripts/audit_table.py
"""
from __future__ import annotations

import pandas as pd

from kerala_rain.config import MAIN_LEAD, SEED, THRESHOLDS_MM
from kerala_rain.gefs import KNOWN_GAPS
from kerala_rain.imerg import BOTH_FILE
from kerala_rain.model_table import COLUMNS, FEATURES, KEYS, TABLE_FILE, TARGETS
from kerala_rain.observations import ROOT
from kerala_rain.split_features import (
    climatology,
    imerg_limits,
    rain_descriptions,
    scaling,
    similarity_weights,
    training_rows,
)
from kerala_rain.splits import development_splits
from kerala_rain.windows import lagged_sources, last_usable_observation, window_hours

LIMITS_OUT = ROOT / "reports" / "imerg_limits_dev.csv"


def verdict(item: str, passed: bool) -> bool:
    print(f"{'PASS' if passed else 'FAIL'}  {item}\n")
    return passed


def observed_dates(table: pd.DataFrame) -> bool:
    """Item 1. Finds which days the stored 3-day sum really used, by trying several end dates."""
    daily = pd.read_parquet(BOTH_FILE).set_index(["state", "district", "imd_label"])["rain_mean_mm"]
    wet = table[table["obs_3day_mm"] > 5].sample(5, random_state=SEED)
    good = True
    for _, row in wet.iterrows():
        rain = daily.loc[row["state"], row["district"]]
        ends = [e for e in range(-4, 3) if abs(sum(rain[row["init_date"] + pd.Timedelta(days=e - k)] for k in range(3))
                                               - row["obs_3day_mm"]) < 1e-6]
        allowed = last_usable_observation(row["init_date"].date())
        good &= ends == [-1]
        print(f"  {row['district']}: start {row['init_date']:%Y-%m-%d}, latest label used is start {ends} days, allowed {allowed}")
    return verdict("1. Observed-rain features stop at start date - 1", good)


def split_years(table: pd.DataFrame) -> bool:
    good = True
    for s in development_splits():
        years = sorted(training_rows(table, s)["year"].unique())
        good &= years == list(s.train) and max(s.train) < min(s.calibrate) and max(s.calibrate) < s.evaluate
        print(f"  evaluate {s.evaluate}: train {years[0]}-{years[-1]}, calibrate {s.calibrate[0]}-{s.calibrate[-1]}")
    return verdict("3. Training, calibration and evaluated years are separate and in order", good)


def learned_values_differ(table: pd.DataFrame) -> bool:
    rows, limits = [], []
    for s in development_splits():
        weights = similarity_weights(table, s, 1.0)
        limits += [imerg_limits(table, s, mm).assign(evaluate=s.evaluate, threshold_mm=mm) for mm in THRESHOLDS_MM[:2]]
        idukki = ("Kerala", "Idukki")
        rows.append({"evaluate": s.evaluate, "Idukki rate, day 60": climatology(table, s, 64.5).loc[idukki, 60],
                     "Idukki p95 mm": rain_descriptions(table, s).loc[idukki, "rain_p95_mm"],
                     "fc2_mean_mm mean": scaling(table, s, ["fc2_mean_mm"]).loc["fc2_mean_mm", "mean"],
                     "Kodagu weight": weights.loc[("Karnataka", "Kodagu"), "weight"],
                     "Idukki IMERG limit": limits[-2].set_index("district").loc["Idukki", "imerg_limit_mm"]})
    values = pd.DataFrame(rows).set_index("evaluate")
    print(values.round(4).to_string())
    found = pd.concat(limits, ignore_index=True)
    found.to_csv(LIMITS_OUT, index=False, float_format="%.3f")
    gone = found[found["imerg_limit_mm"].isna()]
    print(f"  Districts without a fair IMERG limit, by split and threshold ({LIMITS_OUT.name}):")
    print(gone.groupby(["threshold_mm", "evaluate"])["district"].agg(["count", ", ".join]).to_string() if len(gone) else "  none")
    return verdict("2. (early check) Learned values differ between splits", bool((values.nunique() == len(values)).all()))


def columns_are_clean(table: pd.DataFrame) -> bool:
    features = [c for group in FEATURES.values() for c in group]
    print(f"  keys: {', '.join(KEYS)}\n  targets: {', '.join(TARGETS)}")
    for group, names in FEATURES.items():
        print(f"  {group}: {', '.join(names)}")
    dev = table[table["year"] < 2010]
    copies = [f for f in features for t in TARGETS if dev[f].equals(dev[t].astype(dev[f].dtype))]
    good = tuple(table.columns) == COLUMNS and not set(features) & set(TARGETS) and not copies
    return verdict("6. No feature is a target; meanings are in docs/DATA_DICTIONARY.md", good)


def gaps_are_open(table: pd.DataFrame) -> bool:
    lost = {init + pd.Timedelta(days=lead) for init in KNOWN_GAPS for lead in (2, 3)}
    main = {pd.Timestamp(d) for d in lost if lagged_sources(d)[0][0] in KNOWN_GAPS}
    lag = {pd.Timestamp(d) for d in lost} - main
    empty = set(table.loc[table.isna().any(axis=1), "target_label"])
    print(f"  lead {MAIN_LEAD} is hours {window_hours(MAIN_LEAD)}; days absent from the table: {[f'{d:%Y-%m-%d}' for d in main]}; "
          f"days with an empty lag group: {[f'{d:%Y-%m-%d}' for d in empty]}")
    counted = len(pd.read_csv(ROOT / "reports" / "model_table_dropped.csv"))
    print(f"  rows dropped and listed: {counted}; rows with an empty lag group: {int(table.isna().any(axis=1).sum())}")
    return verdict("9. Missing forecasts are dropped or left empty and counted, never filled",
                   not main & set(table["target_label"]) and empty == lag and counted == 33 * len(main))


def main() -> None:
    table = pd.read_parquet(TABLE_FILE)
    checks = [observed_dates(table), learned_values_differ(table), split_years(table), columns_are_clean(table), gaps_are_open(table)]
    if not all(checks):
        raise SystemExit("STOP: a leakage check failed")


if __name__ == "__main__":
    main()
