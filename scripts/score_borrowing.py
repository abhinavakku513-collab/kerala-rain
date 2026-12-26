"""Score the borrowing and soft-label versions for 2006-2009 against IMD and IMERG separately. Fits nothing.

    python scripts/score_borrowing.py      (run run_borrowing.py first)

Real yes/no events only: soft labels never reach this file.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from run_baselines import LIMITS, WORKERS
from run_baselines import PREDICTIONS as BASELINES
from run_borrowing import PREDICTIONS
from score_baselines import (
    INK,
    NOTE,
    RECORD_STYLE,
    REPORTS,
    SCOPES,
    STYLE,
    draw_curves,
    draw_reliability,
    reliability_table,
    save,
    tidy,
    value_table,
)

from kerala_rain.baselines import CLIMATOLOGY, CORRECTED, load_development_rows
from kerala_rain.borrowing import EQUAL, KINDS, NEITHER, VERSIONS
from kerala_rain.episodes import label_episodes
from kerala_rain.scoring import (
    add_alerts,
    add_events,
    interval,
    misses_by_agreement,
    record_views,
    score_all,
    verdict,
    week_draws,
    week_numbers,
    weekly_sum,
    wide,
)
from kerala_rain.splits import development_splits

NAMES = [v.name for v in VERSIONS]
WHOLE = SCOPES[0][0]
MAIN = LIMITS[0]
SLOTS = [("#666666", ":"), ("#257de0", "-"), ("#f47230", "-."), ("#00b894", "-"), ("#8e44ad", "--")]


def score_one(job: tuple[pd.DataFrame, int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, scope = job
    return score_all(rows, [SCOPES[scope]], (CLIMATOLOGY, CORRECTED))


def against(pairs: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Differences as (version minus reference), whichever way round they were stored."""
    kept = pairs[pairs["model_b"] == reference]
    turned = pairs[pairs["model_a"] == reference].rename(columns={"model_a": "model_b", "model_b": "model_a"})
    for part, low, high in (("brier_a_minus_b", "brier_low", "brier_high"), ("ap_a_minus_b", "ap_low", "ap_high")):
        turned = turned.assign(**{part: -turned[part], low: -turned[high], high: -turned[low]})
    return pd.concat([kept, turned], ignore_index=True)


def by_district(rows: pd.DataFrame) -> pd.DataFrame:
    """Brier score of each version minus 'neither', 64.5 mm, one district at a time."""
    out = []
    for (kind, district), group in rows[rows["threshold_mm"] == MAIN].groupby(["kind", "district"]):
        for record, column, view in record_views(group):
            if record not in RECORD_STYLE:
                continue
            chance, y = wide(view, "chance"), wide(view, column).iloc[:, 0].to_numpy()
            dates = chance.index.to_frame(index=False)["target_label"]
            week = week_numbers(dates)
            draws = week_draws(week.max() + 1)
            size = draws @ pd.Series(week).value_counts().sort_index().to_numpy()
            base = (chance[NEITHER] - y) ** 2
            for name in NAMES[1:]:
                change = (chance[name] - y) ** 2 - base
                low, high = interval(weekly_sum(change, week, draws) / size)
                out.append({"kind": kind, "district": district, "record": record, "model": name, "days": len(y), "events": int(y.sum()),
                            "episodes": label_episodes(dates[y == 1]).nunique(), "brier_neither": base.mean(), "brier_change": change.mean(),
                            "low": low, "high": high, "verdict": verdict(low, high)})
    return pd.DataFrame(out)


def choose(scores: pd.DataFrame, pairs: pd.DataFrame, kind: str) -> tuple[str, str, str]:
    """(lowest Brier against IMD at 64.5 mm, its verdict against 'neither', version to carry forward)."""
    here = scores[(scores["kind"] == kind) & (scores["threshold_mm"] == MAIN) & (scores["scope"] == WHOLE) & (scores["record"] == "IMD") & scores["model"].isin(NAMES)]
    best = here.loc[here["brier"].idxmin(), "model"]
    if best == NEITHER:
        return best, "", NEITHER
    row = pairs[(pairs["kind"] == kind) & (pairs["threshold_mm"] == MAIN) & (pairs["scope"] == WHOLE) & (pairs["record"] == "IMD") & (pairs["model_a"] == best) & (pairs["model_b"] == NEITHER)].iloc[0]
    return best, row["brier_verdict"], best if row["brier_high"] < 0 else NEITHER


def draw_changes(pairs: pd.DataFrame, limit: float, counts: dict[str, str]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.4), sharex=True, sharey=True, layout="constrained")
    names = NAMES[1:]
    for ax, kind in zip(axes, KINDS, strict=True):
        for shift, (record, (color, marker)) in zip((-0.16, 0.16), RECORD_STYLE.items(), strict=True):
            one = pairs[(pairs["threshold_mm"] == limit) & (pairs["scope"] == WHOLE) & (pairs["record"] == record) & (pairs["kind"] == kind)
                        & (pairs["model_b"] == NEITHER)].set_index("model_a").loc[names]
            place = [i + shift for i in range(len(names))]
            ax.hlines(place, 1000 * one["brier_low"], 1000 * one["brier_high"], color=color, lw=2, zorder=2)
            for clear in (True, False):
                part = (one["brier_verdict"] == "clear") == clear
                ax.scatter(1000 * one.loc[part, "brier_a_minus_b"], [p for p, k in zip(place, part, strict=True) if k], s=52, marker=marker, zorder=3,
                           facecolor=color if clear else "white", edgecolor=color, lw=1.8, label=f"{counts[record]}: {'clear' if clear else 'no clear difference'}")
        ax.axvline(0, color=INK, lw=1)
        ax.set_title(kind[0].upper() + kind[1:], fontsize=11, color=INK)
        ax.set_xlabel("Change in Brier score x 1000 (left of 0 is better)", fontsize=9, color=INK)
        tidy(ax)
    axes[0].set_yticks(range(len(names)), labels=names)
    axes[0].invert_yaxis()
    handles = {label: h for ax in axes for h, label in zip(*ax.get_legend_handles_labels(), strict=True)}
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=2, fontsize=9, frameon=False)
    fig.suptitle(f"Each version compared with 'neither' (Kerala only, IMD labels)\nAt least {limit} mm ({NOTE[limit]}), Kerala, June-September 2006-2009, 95% weekly intervals", fontsize=12, color=INK)
    save(fig, f"borrowing_changes_{int(limit)}.png")


def main() -> None:
    table, _ = load_development_rows()
    made = pd.read_parquet(PREDICTIONS)
    base = pd.read_parquet(BASELINES)
    base = base[base["model"].isin([CLIMATOLOGY, CORRECTED])]
    rows, levels = {}, []
    for kind in KINDS:
        events = add_events(pd.concat([made[made["kind"] == kind].drop(columns=["chance_before_order"]), base.assign(kind=kind)], ignore_index=True), table, development_splits())
        with_alerts, level = add_alerts(events)
        rows[kind] = with_alerts[with_alerts["role"] == "evaluate"].reset_index(drop=True)
        levels.append(level.assign(kind=kind))
    jobs = [(kind, limit, scope) for kind in KINDS for limit in LIMITS for scope in range(len(SCOPES))]
    with ProcessPoolExecutor(WORKERS) as pool:
        done = list(pool.map(score_one, [(rows[k][rows[k]["threshold_mm"] == mm], s) for k, mm, s in jobs]))
    scores, pairs = (pd.concat([part[i].assign(kind=job[0]) for job, part in zip(jobs, done, strict=True)], ignore_index=True) for i in (0, 1))
    pairs = pd.concat([against(pairs, r) for r in (NEITHER, CLIMATOLOGY, CORRECTED, *NAMES[1:6])], ignore_index=True)
    agreed = pd.concat([misses_by_agreement(rows[k]).assign(kind=k) for k in KINDS], ignore_index=True)
    places = by_district(pd.concat([rows[k][rows[k]["model"].isin(NAMES)] for k in KINDS]))
    bins, values, chosen = [], [], []
    for kind in KINDS:
        best, how, carry = choose(scores, pairs, kind)
        chosen.append({"kind": kind, "lowest_brier": best, "against_neither": how, "carried_forward": carry})
        whole = scores[(scores["kind"] == kind) & (scores["scope"] == WHOLE) & (scores["record"] == "IMD") & (scores["threshold_mm"] == MAIN)].set_index("model")["brier"]
        shown = (NEITHER, *(whole[[n for n in NAMES if n.startswith(start)]].idxmin() for start in ("A trust", "B tau", "A+B")), EQUAL)
        STYLE.update(zip(shown, SLOTS, strict=True))
        every = reliability_table(rows[kind], tuple(NAMES))
        bins.append(every.assign(kind=kind))
        worth = value_table(rows[kind], tuple(NAMES))
        values.append(worth.assign(kind=kind))
        tag = "borrowing_" + kind.lower().replace(" ", "_")
        for limit in NOTE:
            draw_reliability(every, limit, shown, tag)
            draw_curves(rows[kind], worth, limit, shown, tag, f"{kind[0].upper() + kind[1:]} versions")
    for name, data in {"scores": scores, "differences": pairs, "alert_levels": pd.concat(levels), "misses_by_agreement": agreed, "by_district": places,
                       "reliability": pd.concat(bins), "relative_value": pd.concat(values), "choice": pd.DataFrame(chosen)}.items():
        if "threshold_mm" in data:
            data = data.assign(evidence=data["threshold_mm"].map(NOTE))
        data.to_csv(REPORTS / f"borrowing_{name}.csv", index=False, float_format="%.6f")
    for limit in LIMITS:
        first = scores[(scores["threshold_mm"] == limit) & (scores["scope"] == WHOLE)].drop_duplicates("record").set_index("record")
        draw_changes(pairs, limit, {r: f"{r} ({first.loc[r, 'events']} events, {first.loc[r, 'episodes']} episodes)" for r in RECORD_STYLE})

    pd.set_option("display.width", 250)
    whole = scores[(scores["scope"] == WHOLE) & scores["record"].isin(RECORD_STYLE)]
    for (mm, kind, record), group in whole.groupby(["threshold_mm", "kind", "record"]):
        first = group.iloc[0]
        print(f"\n{mm} mm ({NOTE[mm]}), {kind}, {record}: {first['district_days']} district-days, {first['events']} events, {first['episodes']} episodes")
        change = pairs[(pairs["threshold_mm"] == mm) & (pairs["kind"] == kind) & (pairs["record"] == record) & (pairs["scope"] == WHOLE) & (pairs["model_b"] == NEITHER)].set_index("model_a")
        shown = group.set_index("model").loc[[*NAMES, CORRECTED, CLIMATOLOGY], ["brier", "skill_vs_climatology", "average_precision", "miss_rate", "false_alarm_ratio", "alerts_per_district_season"]]
        print(shown.join((change[["brier_a_minus_b", "brier_low", "brier_high"]] * 1000).round(2)).join(change[["brier_verdict", "ap_verdict"]]).round(4).to_string())
    year = pairs[(pairs["threshold_mm"] == MAIN) & (pairs["model_b"] == NEITHER) & pairs["record"].isin(RECORD_STYLE) & pairs["model_a"].isin(NAMES)]
    print("\nBrier change x 1000 against 'neither' by period, 64.5 mm\n" + (1000 * year.pivot(index=["kind", "record", "scope"], columns="model_a", values="brier_a_minus_b")).round(2).to_string())
    print("\nMiss rate by who saw the event\n" + agreed[agreed["threshold_mm"] == MAIN].pivot(index=["kind", "model"], columns="event_seen_by", values="miss_rate").round(4).to_string())
    print("\nDistricts, count of clear changes, 64.5 mm\n" + places.assign(result=places["verdict"].where(places["verdict"] != "clear", places["brier_change"].map(lambda c: "clear, better" if c < 0 else "clear, worse")))
          .groupby(["kind", "record", "model"])["result"].value_counts().unstack(fill_value=0).to_string())
    print("\n" + pd.DataFrame(chosen).to_string(index=False))


if __name__ == "__main__":
    main()
