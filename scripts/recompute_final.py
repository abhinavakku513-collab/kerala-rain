"""Work out the final test's scores again from the saved predictions alone. Uses none of the project's own code.

    python scripts/recompute_final.py      (run final_test.py first)

The IMERG yes/no comes from the saved predictions, because its limits need training years that are not in that file.
Everything else, also each alert level, is worked out here. Writes reports/final_recheck.csv.
"""
import numpy as np
import pandas as pd

FINAL, OUT = "reports/final", "reports/final_recheck.csv"
MAIN, CORRECTED, CLIMATOLOGY = "with moisture and wind", "corrected forecast", "climatology"
TARGET, GAP_DAYS = 0.10, 2
KEYS = ["threshold_mm", "scope", "record", "model"]
SCOPES = {"2010-2019": range(2010, 2020), "without 2018 and 2019": range(2010, 2018), "2013-2019": range(2013, 2020), **{str(y): [y] for y in range(2010, 2020)}}


def episode_numbers(days: pd.Series) -> pd.Series:
    """A new episode starts when more than 2 days pass without an event anywhere in Kerala."""
    unique = pd.Series(np.sort(days.unique()))
    number = (unique.diff().dt.days > GAP_DAYS).cumsum()
    return days.map(dict(zip(unique, number, strict=True)))


def mean_loss(events: pd.DataFrame, missed: pd.Series) -> tuple[float, int]:
    """(average share of each episode's events that were missed, number of episodes)."""
    shares = missed.astype(float).groupby(episode_numbers(events["target_label"])).mean()
    return float(shares.mean()), len(shares)


def alert_level(events: pd.DataFrame) -> float:
    """Highest level whose (summed loss + 1) / (episodes + 1) stays within the target. -inf means always alert."""
    best = -np.inf
    for level in np.sort(events["chance"].unique()):
        loss, n = mean_loss(events, events["chance"] < level)
        if (loss * n + 1) / (n + 1) > TARGET + 1e-12:
            break
        best = level
    return best


def score(rows: pd.DataFrame, record: str) -> dict:
    seen, alert = rows[record] == 1, rows["alert_again"]
    hit, missed, false = int((seen & alert).sum()), int((seen & ~alert).sum()), int((~seen & alert).sum())
    by_episode, episodes = mean_loss(rows[seen], ~alert[seen])
    return {"district_days": len(rows), "events": hit + missed, "episodes": episodes, "brier": float(((rows["chance"] - rows[record]) ** 2).mean()),
            "miss_rate": missed / (hit + missed), "false_alarm_ratio": false / (hit + false) if hit + false else np.nan, "miss_rate_by_episode": by_episode}


def main() -> None:
    rows = pd.read_parquet(f"{FINAL}/predictions.parquet")
    if ((rows["imd_max_mm"] >= rows["threshold_mm"]) != (rows["imd"] == 1)).any():
        raise SystemExit("STOP: a saved IMD event does not match its rainfall")
    old = rows[(rows["role"] == "calibrate") & (rows["imd_max_mm"] >= rows["threshold_mm"])]
    group = ["threshold_mm", "evaluate", "model"]
    levels = {k: alert_level(g) for k, g in old.groupby(group)}
    now = rows[rows["role"] == "evaluate"].copy()
    now["alert_again"] = now["chance"] >= [levels[k] for k in zip(*(now[c] for c in group), strict=True)]
    print(f"{len(now)} evaluated predictions; alerts that differ from the saved ones: {(now['alert_again'] != now['alert']).sum()}")

    out = []
    for (limit, model), part in now.groupby(["threshold_mm", "model"]):
        for scope, years in SCOPES.items():
            for record in ("IMD", "IMERG"):
                use = part[part["evaluate"].isin(years) & part[record.lower()].notna()]
                out.append({"threshold_mm": limit, "scope": scope, "record": record, "model": model, **score(use, record.lower())})
    mine = pd.DataFrame(out)
    for name, other in {"skill_vs_climatology": CLIMATOLOGY, "skill_vs_corrected": CORRECTED}.items():
        reference = mine[mine["model"] == other].set_index(KEYS[:3])["brier"]
        mine[name] = 1 - mine["brier"] / reference.reindex(pd.MultiIndex.from_frame(mine[KEYS[:3]])).to_numpy()

    saved = pd.read_csv(f"{FINAL}/scores.csv").query("block_weeks == 1")
    columns = [c for c in mine if c not in KEYS]
    both = mine.merge(saved[KEYS + columns], on=KEYS, suffixes=("_again", "_saved"), validate="one_to_one")
    gaps = {c: (both[f"{c}_again"] - both[f"{c}_saved"]).abs().max() for c in columns}
    blanks = sum(int((both[f"{c}_again"].isna() != both[f"{c}_saved"].isna()).sum()) for c in columns)
    both.to_csv(OUT, index=False, float_format="%.6f")

    print("\n64.5 mm, 2010-2019: recalculated / saved")
    for r in both[(both["threshold_mm"] == 64.5) & (both["scope"] == "2010-2019")].to_dict("records"):
        print(f"\n{r['record']}, {r['model']}")
        for c in columns:
            print(f"  {c:22} {r[c + '_again']:>14.6f} {r[c + '_saved']:>14.6f}")
    print("\nLargest difference over every model, limit and period (saved numbers have 6 decimals):")
    print(pd.Series(gaps).map("{:.1e}".format).to_string())
    print(f"{len(both)} of {len(mine)} rows compared, {len(columns)} numbers each; blanks that differ: {blanks}")
    if len(both) != len(mine) or blanks or max(gaps.values()) > 1e-6 or (now["alert_again"] != now["alert"]).any():
        raise SystemExit("STOP: a number does not match")
    print("ALL MATCH")


if __name__ == "__main__":
    main()
