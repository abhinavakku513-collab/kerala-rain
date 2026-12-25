"""Group extreme days into rain episodes.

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
