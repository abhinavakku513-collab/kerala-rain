"""Work out the 2021-2025 test again from the saved predictions. Uses none of the project's own code.

    python scripts/recompute_final_2021_2025.py      (after the test has been run; it does not run the test)

Rebuilt here: the IMERG limits and events, episodes, every score, every interval and every verdict.
The intervals are made twice: with the test's own random draws (they must match), and with 5 other seeds
(to see whether a verdict depends on the draw). Writes reports/extra_test_recheck.csv and reports/extra_test_recheck_seeds.csv.
"""
from itertools import pairwise

import numpy as np
import pandas as pd

SAVED, REPORTS = "reports/final_2021_2025", "reports"
PREDICTIONS = "data/interim/final_2021_2025/predictions.parquet"
TABLE = "data/interim/model_table.parquet"
MAIN, CORRECTED, CLIMATOLOGY = "with moisture and wind", "corrected forecast", "climatology"
LEVELS = {"Signal": 0.015822, "Strong signal": 0.298479}
REPEATS, SEED, OTHER_SEEDS = 2000, 42, (1, 2, 3, 4, 5)
SCOPES = {"2021-2025": range(2021, 2026), **{str(y): [y] for y in range(2021, 2026)}}
RECORDS = {"IMD": "imd_again", "IMERG": "imerg_again"}


def stop_if(wrong: bool, message: str) -> None:
    if wrong:
        raise SystemExit(f"STOP: {message}")


def own_events(rows: pd.DataFrame) -> pd.DataFrame:
    """IMD and IMERG events from the rain itself. The IMERG limit is the k-th wettest training day, k = number of IMD events."""
    past = pd.read_parquet(TABLE, columns=["year", "state", "district", "imd_max_mm", "imerg_max_mm"], filters=[("state", "==", "Kerala"), ("year", "<=", 2015)])
    limits = {}
    for limit in rows["threshold_mm"].unique():
        for district, days in past.groupby("district"):
            k = int((days["imd_max_mm"] >= limit).sum())
            limits[limit, district] = days["imerg_max_mm"].nlargest(k).iloc[-1] if k else np.nan
    mine = np.array([limits[k] for k in zip(rows["threshold_mm"], rows["district"], strict=True)])
    fair = rows["imerg_limit_mm"].notna()  # districts judged unfair for 115.6 mm stay out
    stop_if(np.abs(mine[fair] - rows.loc[fair, "imerg_limit_mm"]).max() > 1e-9, "an IMERG limit does not match")
    stop_if(bool((~fair & (rows["threshold_mm"] == 64.5)).any()), "a district has no IMERG limit at 64.5 mm")
    return rows.assign(imd_again=(rows["imd_max_mm"] >= rows["threshold_mm"]).astype(int), imerg_again=np.where(fair, rows["imerg_max_mm"] >= mine, np.nan))


def episode_numbers(days: pd.Series) -> pd.Series:
    """A new episode starts when more than 2 days pass without an event day."""
    unique = pd.Series(np.sort(days.unique()))
    return days.map(dict(zip(unique, (unique.diff().dt.days > 2).cumsum(), strict=True)))


def blocks(days: pd.Series, weeks: int) -> pd.Series:
    """Calendar weeks, or pairs of them counted from each season's first week."""
    monday = days - pd.to_timedelta(days.dt.day_of_week, unit="D")
    first = monday.groupby(days.dt.year).transform("min")
    return days.dt.year * 100 + (monday - first).dt.days // 7 // weeks


def draws(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).multinomial(n, [1 / n] * n, size=REPEATS)


def ends(top: np.ndarray, bottom: np.ndarray, times: np.ndarray, scale: float = 1.0) -> tuple[float, float]:
    """95% interval of sum(top) / sum(bottom) when whole blocks are drawn again."""
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = (times @ top) / (times @ bottom) * scale
    return tuple(np.percentile(ratio[np.isfinite(ratio)], [2.5, 97.5]))


def alert_parts(rows: pd.DataFrame, seen: str, level: float) -> tuple[dict, dict]:
    """(counts, {measure: (top per block, bottom per block, scale)}) with one column per block length."""
    on, real = rows["chance"] >= level, rows[seen] == 1
    events = rows[real].assign(missed=(~on[real]).astype(float), episode=episode_numbers(rows.loc[real, "target_label"]))
    each = events.groupby("episode").agg(share=("missed", "mean"), start=("target_label", "min"))
    counts = {"district_days": len(rows), "events": int(real.sum()), "episodes": len(each), "signal_episodes": episode_numbers(rows.loc[on, "target_label"]).nunique()}
    season = len(rows) / (rows["year"].nunique() * rows["district"].nunique())
    parts = {}
    for weeks in (1, 2):
        block = blocks(rows["target_label"], weeks)
        names = np.sort(block.unique())
        per = lambda v, b=block, n=names: v.astype(float).groupby(b).sum().reindex(n, fill_value=0).to_numpy()
        start = each["start"].map(dict(zip(rows["target_label"], block, strict=True)))
        hit, miss, false, size = per(on & real), per(~on & real), per(on & ~real), per(on | True)
        parts[weeks] = {"miss_rate_by_episode": (per(each["share"], start), per(each["share"] * 0 + 1, start), 1), "miss_rate": (miss, hit + miss, 1),
                        "false_alarm_ratio": (false, hit + false, 1), "csi": (hit, hit + miss + false, 1),
                        "alerts_per_district_season": (hit + false, size, season), "false_alarms_per_district_season": (false, size, season)}
    return counts, parts


def alert_table(main: pd.DataFrame, seed: int, scopes: dict) -> pd.DataFrame:
    out = []
    for scope, years in scopes.items():
        for record, seen in RECORDS.items():
            for rule, level in LEVELS.items():
                counts, parts = alert_parts(main[main["year"].isin(years)], seen, level)
                row = {"scope": scope, "record": record, "rule": rule, **counts}
                for weeks, measures in parts.items():
                    times = draws(len(measures["csi"][0]), seed)
                    for name, (top, bottom, scale) in measures.items():
                        row[name] = top.sum() / bottom.sum() * scale
                        row[f"{name}_low_{weeks}w"], row[f"{name}_high_{weeks}w"] = ends(top, bottom, times, scale)
                out.append(row)
    return pd.DataFrame(out)


def brier_tables(rows: pd.DataFrame, seed: int, scopes: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    scores, changes = [], []
    for (limit, scope), years in {(m, s): y for m in rows["threshold_mm"].unique() for s, y in scopes.items()}.items():
        for record, seen in RECORDS.items():
            use = rows[(rows["threshold_mm"] == limit) & rows["year"].isin(years) & rows[seen].notna()]
            errors = use.assign(e=(use["chance"] - use[seen]) ** 2).pivot(index=["target_label", "district"], columns="model", values="e")
            stop_if(errors.isna().any().any(), "the models do not cover the same rows")
            truth = use[use["model"] == MAIN]
            real = truth.loc[truth[seen] == 1, "target_label"]
            for weeks in (1, 2):
                keys = {"threshold_mm": limit, "scope": scope, "record": record, "block_weeks": weeks}
                block = blocks(errors.index.get_level_values(0).to_series(index=errors.index), weeks)
                total, size = errors.groupby(block).sum(), errors.groupby(block).size().to_numpy(float)
                times = draws(len(size), seed)
                for model in errors:
                    row = keys | {"model": model, "district_days": len(errors), "events": len(real), "episodes": episode_numbers(real).nunique(),
                                  "event_rate": len(real) / len(errors), "brier": errors[model].mean()}
                    if limit == 64.5:
                        for short, other in (("climatology", CLIMATOLOGY), ("corrected", CORRECTED)):
                            row[f"skill_vs_{short}"] = 1 - errors[model].mean() / errors[other].mean()
                            high, low = ends(total[model].to_numpy(), total[other].to_numpy(), times)
                            row[f"skill_vs_{short}_low"], row[f"skill_vs_{short}_high"] = 1 - low, 1 - high
                    scores.append(row)
                for other in (CLIMATOLOGY, CORRECTED) if limit == 64.5 else ():
                    gap = total[MAIN].to_numpy() - total[other].to_numpy()
                    low, high = ends(gap, size, times)
                    changes.append(keys | {"reference": other, "brier_difference": gap.sum() / size.sum(), "low": low, "high": high})
    return pd.DataFrame(scores), pd.DataFrame(changes)


def own_verdicts(alerts: pd.DataFrame, changes: pd.DataFrame) -> pd.DataFrame:
    """The wording of section 6 of the lock file, from the wider interval."""
    out = []
    for record in RECORDS:
        for test, rule, name, limit, count in (("A", "Signal", "miss_rate_by_episode", 0.10, "episodes"), ("B", "Strong signal", "false_alarm_ratio", 0.50, "signal_episodes")):
            r = alerts[(alerts["scope"] == "2021-2025") & (alerts["record"] == record) & (alerts["rule"] == rule)].iloc[0]
            low, high = max(((r[f"{name}_low_{w}w"], r[f"{name}_high_{w}w"]) for w in (1, 2)), key=lambda v: v[1] - v[0])
            words = "not enough evidence" if r[count] < 10 else "met" if r[name] <= limit else "clearly missed" if low > limit else "above target, not clearly"
            out.append({"test": test, "record": record, "against": f"{limit:.0%}", "measured": r[name], "low": low, "high": high, "verdict": words})
        for other in (CLIMATOLOGY, CORRECTED):
            both = changes[(changes["scope"] == "2021-2025") & (changes["record"] == record) & (changes["reference"] == other)]
            r = both.loc[(both["high"] - both["low"]).idxmax()]
            words = "clearly better" if r["high"] < 0 else "clearly worse" if r["low"] > 0 else "no clear difference"
            out.append({"test": "C", "record": record, "against": other, "measured": r["brier_difference"], "low": r["low"], "high": r["high"], "verdict": words})
    return pd.DataFrame(out)


def compare(name: str, mine: pd.DataFrame, keys: list[str]) -> dict:
    """Every number of a saved table against the same number made here."""
    saved = pd.read_csv(f"{SAVED}/{name}.csv", dtype={"scope": str})
    numbers = [c for c in saved.select_dtypes("number") if c not in keys]
    both = mine.merge(saved, on=keys, suffixes=("_again", "_saved"), validate="one_to_one")
    absent = [c for c in numbers if f"{c}_again" not in both]
    a, b = (both[[f"{c}{end}" for c in numbers if c not in absent]].to_numpy(float) for end in ("_again", "_saved"))
    good = len(both) == len(saved) == len(mine) and not absent and np.array_equal(np.isnan(a), np.isnan(b))
    gap = float(np.nanmax(np.abs(a - b)))
    return {"table": name, "rows": len(saved), "numbers": int(np.isfinite(b).sum()), "largest_gap": gap, "same": good and gap < 1e-6, "not_rebuilt": ", ".join(absent)}


def small_tables(rows: pd.DataFrame, main: pd.DataFrame) -> list[dict]:
    kinds = {"both records": (1, 1), "IMD only": (1, 0), "IMERG only": (0, 1)}
    missed = []
    for kind, (imd, imerg) in kinds.items():
        use = main[(main["imd_again"] == imd) & (main["imerg_again"] == imerg)]
        for rule, level in LEVELS.items():
            lost = int((use["chance"] < level).sum())
            missed.append({"threshold_mm": 64.5, "rule": rule, "event_seen_by": kind, "events": len(use), "missed": lost, "episodes": episode_numbers(use["target_label"]).nunique(), "miss_rate": lost / len(use)})
    edges = [0, .02, .05, .1, .2, .3, .5, .7, 1.0]
    bins = pd.cut(main["chance"], edges, right=False, labels=edges[:-1]).astype(float)
    chart = pd.concat([main.groupby(bins).agg(count=("chance", "size"), mean_forecast=("chance", "mean"), observed=(seen, "mean")).rename_axis("low").reset_index().assign(record=r)
                       for r, seen in RECORDS.items()])
    chart["high"] = chart["low"].map(dict(pairwise(edges)))
    huge = []
    for scope, years in SCOPES.items():
        use = main[main["year"].isin(years)]
        days = use.loc[use["imd_max_mm"] >= 204.5, "target_label"]
        huge.append({"threshold_mm": 204.5, "scope": scope, "record": "IMD", "district_days": len(use), "events": len(days), "episodes": episode_numbers(days).nunique()})
    return [compare("misses_by_agreement", pd.DataFrame(missed), ["threshold_mm", "rule", "event_seen_by"]), compare("reliability", chart, ["record", "low"]),
            compare("counts_204", pd.DataFrame(huge), ["threshold_mm", "scope", "record"])]


def main() -> None:
    rows = own_events(pd.read_parquet(PREDICTIONS))
    stop_if(bool((rows["imd_again"] != rows["imd"]).any() or (rows["imerg_again"].fillna(-1) != rows["imerg"].fillna(-1)).any()), "a saved event does not match its rain")
    first = pd.read_parquet(PREDICTIONS.replace("predictions", "raw_predictions"))
    keys = ["target_label", "district", "threshold_mm", "model"]
    pair = rows.merge(first, on=keys, suffixes=("", "_first"), validate="one_to_one")
    stop_if(len(pair) != len(rows) or bool((pair["chance"] != pair["chance_first"]).any()), "a chance changed after it was first saved")
    top = rows[(rows["model"] == MAIN) & (rows["threshold_mm"] == 64.5)].reset_index(drop=True)

    alerts = alert_table(top, SEED, SCOPES)
    scores, changes = brier_tables(rows, SEED, SCOPES)
    checks = pd.DataFrame([compare("signals", alerts, ["scope", "record", "rule"]), compare("brier", scores, ["threshold_mm", "scope", "record", "block_weeks", "model"]),
                           compare("brier_differences", changes, ["threshold_mm", "scope", "record", "block_weeks", "reference"]), *small_tables(rows, top)])
    saved = pd.read_csv(f"{SAVED}/verdicts.csv")
    mine = own_verdicts(alerts, changes)
    checks.loc[len(checks)] = {"table": "verdicts (wording)", "rows": len(saved), "numbers": len(saved), "largest_gap": 0.0, "same": mine["verdict"].tolist() == saved["verdict"].tolist(), "not_rebuilt": ""}
    checks.to_csv(f"{REPORTS}/extra_test_recheck.csv", index=False)
    print(checks.to_string(index=False))

    whole = {"2021-2025": SCOPES["2021-2025"]}
    tries = pd.concat([own_verdicts(alert_table(top, s, whole), brier_tables(rows[rows["threshold_mm"] == 64.5], s, whole)[1]).assign(seed=s) for s in OTHER_SEEDS])
    tries.to_csv(f"{REPORTS}/extra_test_recheck_seeds.csv", index=False, float_format="%.6f")
    print("\nVerdicts with other random draws:")
    print(tries.groupby(["test", "record", "against"], sort=False).agg(low_from=("low", "min"), low_to=("low", "max"), high_from=("high", "min"), high_to=("high", "max"), verdicts=("verdict", lambda v: " / ".join(sorted(set(v))))).round(4).to_string())
    stop_if(not checks["same"].all(), "a number does not match")
    print("ALL MATCH")


if __name__ == "__main__":
    main()
