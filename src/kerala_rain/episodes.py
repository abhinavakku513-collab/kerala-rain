"""Group heavy-rain days into rain episodes.

One storm can cause events in ten districts over four days. That is one
independent piece of evidence, not forty.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def label_episodes(event_dates, max_gap_days: int = 2) -> pd.Series:
    """Map each unique event date to an episode number, starting at 0.

    Dates at most `max_gap_days` apart belong to the same episode.
    """
    d = pd.DatetimeIndex(pd.to_datetime(pd.Series(list(event_dates)))).unique().sort_values()
    if len(d) == 0:
        return pd.Series(dtype="int64")
    gaps = np.diff(d.values).astype("timedelta64[D]").astype(int)
    return pd.Series(np.concatenate([[0], np.cumsum(gaps > max_gap_days)]), index=d)


def longest_episode(event_dates, max_gap_days: int = 2) -> tuple[int, pd.Timestamp, pd.Timestamp]:
    """(days, first date, last date) of the longest episode, counting both end dates."""
    labels = label_episodes(event_dates, max_gap_days)
    if labels.empty:
        return 0, pd.NaT, pd.NaT
    ends = labels.index.to_series().groupby(labels.to_numpy()).agg(["min", "max"])
    days = (ends["max"] - ends["min"]).dt.days + 1
    k = days.idxmax()
    return int(days[k]), ends.loc[k, "min"], ends.loc[k, "max"]


def refuse_missing(daily: pd.DataFrame) -> None:
    """A missing day compares as "below the threshold", so it must never get that far."""
    if daily["rain_max_mm"].isna().any():
        raise ValueError("missing district values: drop and report them first")


def count_events(daily: pd.DataFrame, threshold_mm: float, max_gap_days: int) -> dict:
    """Events and episodes in one period of the daily district table.

    An event is one district on one day. Missing days are refused, not counted as dry.
    """
    refuse_missing(daily)
    dates = daily.loc[daily["rain_max_mm"] >= threshold_mm, "imd_label"]
    days, first, last = longest_episode(dates, max_gap_days)
    return {
        "events": len(dates),
        "event_days": dates.nunique(),
        "episodes": label_episodes(dates, max_gap_days).nunique(),
        "longest_episode_days": days,
        "longest_start": first,
        "longest_end": last,
    }
