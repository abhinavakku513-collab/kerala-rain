"""Gate A: does Kerala have enough separate rain episodes? Observations only, no model.

    python scripts/gate_a.py        (run scripts/check_imd.py first)
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from kerala_rain.config import KERALA, MIN_GATE_EPISODES, SEASON_MONTHS, THRESHOLDS_MM
from kerala_rain.episodes import count_events, refuse_missing
from kerala_rain.observations import DAILY_FILE, ROOT, YEARS
from kerala_rain.splits import DEV_YEARS, split_for

GAPS_DAYS = (0, 1, 2)
WINDOWS = [split_for(year).calibrate for year in range(2006, 2020)]
CSV = ROOT / "reports" / "gate_a.csv"
CHART = ROOT / "reports" / "gate_a.png"
COLOURS = dict(zip(THRESHOLDS_MM, ("#257de0", "#f47230", "#00b894"), strict=True))


def kerala_season(daily: pd.DataFrame) -> pd.DataFrame:
    """Kerala's June-September rows. Refuses absent days and missing rain."""
    season = daily[(daily["state"] == "Kerala") & daily["imd_label"].dt.month.isin(SEASON_MONTHS)]
    days = pd.date_range(f"{YEARS[0]}-01-01", f"{YEARS[-1]}-12-31")
    days = days[days.month.isin(SEASON_MONTHS)]
    wanted = pd.MultiIndex.from_product([KERALA, days])
    absent = wanted.difference(pd.MultiIndex.from_frame(season[["district", "imd_label"]]))
    if len(absent):
        raise ValueError(f"{len(absent)} district-days are absent, first {absent[0]}")
    refuse_missing(season)
    return season


def count_table(season: pd.DataFrame) -> pd.DataFrame:
    """Counts for every year, every 3-year window and all years together."""
    periods = [("year", (y,)) for y in YEARS] + [("window", w) for w in WINDOWS] + [("all", YEARS)]
    rows = []
    for gap in GAPS_DAYS:
        for limit in THRESHOLDS_MM:
            for kind, years in periods:
                part = season[season["imd_label"].dt.year.isin(years)]
                name = str(years[0]) if len(years) == 1 else f"{years[0]}-{years[-1]}"
                rows.append({"gap_days": gap, "threshold_mm": limit, "period_type": kind, "period": name,
                             **count_events(part, limit, gap)})
    return pd.DataFrame(rows)


def summarise(counts: pd.DataFrame) -> pd.DataFrame:
    """Fewest and most episodes in any window. The gate needs the fewest to be enough."""
    w = counts[counts["period_type"] == "window"].groupby(["gap_days", "threshold_mm"])
    out = w["episodes"].agg(fewest="min", most="max")
    out["windows_below_10"] = w["episodes"].agg(lambda s: int((s < MIN_GATE_EPISODES).sum()))
    whole = counts[counts["period_type"] == "all"].set_index(["gap_days", "threshold_mm"])
    out = out.join(whole[["events", "event_days", "episodes", "longest_episode_days",
                          "longest_start", "longest_end"]])
    out["passes"] = out["fewest"] >= MIN_GATE_EPISODES
    return out


def main_threshold(summary: pd.DataFrame, gap: int) -> float | None:
    """SPEC section 5: the highest threshold with enough episodes in every window."""
    ok = summary.loc[gap]
    passing = ok.index[ok["passes"]]
    return float(max(passing)) if len(passing) else None


def clustering(season: pd.DataFrame, limit: float) -> dict[str, float]:
    """How event days cluster, using 2000-2009 only. It helps to choose the gap."""
    refuse_missing(season)
    dev = season[season["imd_label"].dt.year.isin(DEV_YEARS)]
    event = dev.groupby("imd_label")["rain_max_mm"].max() >= limit
    nxt, after = (event.reindex(event.index + pd.Timedelta(days=k)).to_numpy() for k in (1, 2))
    now = event.to_numpy()
    follows = now & pd.notna(nxt)
    quiet_between = now & (nxt == False) & pd.notna(after)
    return {
        "any_day": now.mean(),
        "day_after_event": nxt[follows].astype(bool).mean(),
        "two_days_after_with_quiet_day_between": after[quiet_between].astype(bool).mean(),
        "cases_with_quiet_day_between": int(quiet_between.sum()),
    }


def draw(counts: pd.DataFrame) -> None:
    ink, muted = "#191919", "#666666"
    w = counts[counts["period_type"] == "window"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), sharey=True, layout="constrained")
    for ax, gap in zip(axes, GAPS_DAYS, strict=True):
        for limit in THRESHOLDS_MM:
            line = w[(w["gap_days"] == gap) & (w["threshold_mm"] == limit)]
            ax.plot(range(len(line)), line["episodes"], color=COLOURS[limit], lw=2, marker="o", ms=6,
                    markeredgecolor="white", clip_on=False, zorder=3, label=f"{limit} mm or more")
        ax.axhline(MIN_GATE_EPISODES, color=ink, lw=1, ls="--")
        ax.set_title(f"Gap {gap}: " + ("every date counts alone" if gap == 0
                     else f"dates up to {gap} day{'s' if gap > 1 else ''} apart joined"),
                     fontsize=11, color=ink, loc="left")
        ax.set_xticks(range(0, len(WINDOWS), 2), [f"{a}-{b % 100:02d}" for a, _, b in WINDOWS[::2]],
                      rotation=45, ha="right")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(colors=muted, length=0)
    axes[0].set_ylabel("Episodes in the 3-year window", color=muted)
    axes[-1].annotate(f"minimum: {MIN_GATE_EPISODES}", (1, MIN_GATE_EPISODES), xytext=(5, 0),
                      xycoords=("axes fraction", "data"), textcoords="offset points", va="center",
                      fontsize=9, color=ink)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle("Kerala heavy-rain episodes in each 3-year calibration window\n"
                 "June to September, IMD gridded rainfall, highest cell in any district",
                 fontsize=13, color=ink, x=0.01, ha="left")
    fig.savefig(CHART, dpi=150)
    plt.close(fig)


def main() -> None:
    season = kerala_season(pd.read_parquet(DAILY_FILE))
    print(f"{len(season)} district-days, none absent or missing")
    counts = count_table(season)
    counts.to_csv(CSV, index=False)
    draw(counts)

    by_period = counts[counts["period_type"] != "all"]
    for kind in ("year", "window"):
        part = by_period[by_period["period_type"] == kind]
        events = part[part["gap_days"] == 0].pivot(index="period", columns="threshold_mm", values="events")
        episodes = part.pivot(index="period", columns=["gap_days", "threshold_mm"], values="episodes")
        print(f"\nEvents (district-days) per {kind}\n{events.to_string()}")
        print(f"\nEpisodes per {kind}, by gap and threshold\n{episodes.to_string()}")
    summary = summarise(counts)
    print(f"\nWindows compared with the minimum of {MIN_GATE_EPISODES}; other columns cover 2000-2019")
    print(summary.to_string())
    for limit in THRESHOLDS_MM[:2]:
        chances = {k: round(float(v), 2) for k, v in clustering(season, limit).items()}
        print(f"Chance of a Kerala event day at {limit} mm, 2000-2009: {chances}")
    for gap in GAPS_DAYS:
        limit = main_threshold(summary, gap)
        print(f"Gap {gap}: " + (f"PASS, main threshold {limit} mm" if limit else "FAIL, no threshold passes"))


if __name__ == "__main__":
    main()
