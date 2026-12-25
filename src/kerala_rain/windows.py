"""Line up GEFS forecasts with IMD rain days.

IMD: the value labelled date D is rain from 03 UTC on D-1 to 03 UTC on D
(08:30 IST to 08:30 IST). The label marks the END of the 24 hours.

GEFS reforecast: starts at 00 UTC on the init date. Rain (APCP) is stored in
buckets: 3-hour buckets ending at 3, 9, 15, ... hours, and 6-hour buckets
ending at 6, 12, 18, ... hours. The 6-hour bucket INCLUDES the 3-hour one.

lead 1 = forecast hours 3-27,  IMD label init + 1 day
lead 2 = forecast hours 27-51, IMD label init + 2 days  (the main task)
"""
from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np

Bucket = tuple[int, int]  # (start hour, end hour)


def window_hours(lead: int) -> Bucket:
    if lead < 1:
        raise ValueError("lead must be 1 or more")
    start = 24 * (lead - 1) + 3
    return start, start + 24


def target_label(init: date, lead: int) -> date:
    """IMD date label that matches this forecast."""
    window_hours(lead)
    return init + timedelta(days=lead)


def last_usable_observation(init: date) -> date:
    """Latest IMD label allowed as an input feature.

    The value labelled `init` ends at 03 UTC, AFTER the 00 UTC start, so it is
    not allowed. This is deliberately strict.
    """
    return init - timedelta(days=1)


def bucket_terms(lead: int) -> list[tuple[int, Bucket]]:
    """Signed buckets that add up to exactly the 24-hour window."""
    s, _ = window_hours(lead)
    return [
        (+1, (s - 3, s + 3)),    # 6-hour bucket that straddles the start
        (-1, (s - 3, s)),        # remove its first 3 hours
        (+1, (s + 3, s + 9)),
        (+1, (s + 9, s + 15)),
        (+1, (s + 15, s + 21)),
        (+1, (s + 21, s + 24)),  # final 3-hour bucket
    ]


def needed_buckets(lead: int) -> set[Bucket]:
    return {b for _, b in bucket_terms(lead)}


def accumulate(buckets: dict[Bucket, np.ndarray], lead: int, tol_mm: float = 0.11) -> np.ndarray:
    """24-hour rain in mm. Fails loudly on absent, missing, infinite or inconsistent buckets.

    GEFS stores rain in steps, usually 0.1 mm, so a 6-hour bucket can be just under one
    step below the 3-hour bucket inside it.
    `gefs.daily_rain` passes the real step of each file.
    """
    missing = needed_buckets(lead) - set(buckets)
    if missing:
        raise KeyError(f"missing APCP buckets: {sorted(missing)}")
    bad = [b for b in sorted(needed_buckets(lead)) if not np.isfinite(buckets[b]).all()]
    if bad:
        raise ValueError(f"missing or infinite rain in APCP buckets: {bad}")
    s, _ = window_hours(lead)
    six, three = np.asarray(buckets[(s - 3, s + 3)]), np.asarray(buckets[(s - 3, s)])
    if np.any(six < three - tol_mm):
        raise ValueError("a 6-hour bucket is smaller than the 3-hour bucket inside it")
    total = sum(sign * np.asarray(buckets[b], dtype="float64") for sign, b in bucket_terms(lead))
    if np.min(total) < -tol_mm:
        raise ValueError("negative 24-hour rain: bucket meaning is probably wrong")
    return np.clip(total, 0, None)


def imerg_window(label: date) -> tuple[datetime, datetime]:
    """UTC start (included) and end (excluded) matching an IMD label.

    Sum the 48 half-hour rates in this window and multiply by 0.5 to get mm.
    Never use a ready-made UTC-day IMERG product: its day is 3 hours off.
    """
    end = datetime(label.year, label.month, label.day, 3, tzinfo=UTC)
    return end - timedelta(days=1), end


def lagged_sources(label: date) -> list[tuple[date, int]]:
    """(init date, lead) pairs that predict the same rain day.

    The second is one day older. It adds 5 members but roughly doubles the
    download. Treat it as a separate group because it is usually less accurate.
    """
    return [(label - timedelta(days=lead), lead) for lead in (2, 3)]
