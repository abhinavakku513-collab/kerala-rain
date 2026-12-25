"""Compare two rainfall records, because neither one is the perfect truth.

IMD comes from gauges and is the main record. IMERG comes mainly from
satellites. IMERG amounts can be biased over the Western Ghats, so we do not
use the same mm limit for both. We give IMERG the limit that makes events
equally common in the TRAINING years, then ask whether both records pick the
same days.
"""
from __future__ import annotations

import numpy as np


def matched_threshold(imd_train, imerg_train, limit_mm: float) -> float:
    """IMERG limit with about the same event frequency as IMD at `limit_mm`.

    Use training years and one district at a time. NaN means IMD had no event,
    so no fair limit exists.
    """
    a, b = np.asarray(imd_train, float), np.asarray(imerg_train, float)
    if a.shape != b.shape:
        raise ValueError("records must cover the same days")
    ok = ~(np.isnan(a) | np.isnan(b))
    k = int((a[ok] >= limit_mm).sum())
    return float(np.sort(b[ok])[-k]) if k else float("nan")


def agreement(event_a, event_b) -> dict[str, float]:
    """`overlap` is days both call an event / days either does (1 = identical)."""
    a, b = np.asarray(event_a, float), np.asarray(event_b, float)
    if np.isnan(a).any() or np.isnan(b).any():
        raise ValueError("missing values: drop and count them first")
    a, b = a.astype(bool), b.astype(bool)
    both, either = int((a & b).sum()), int((a | b).sum())
    return {"both": both, "only_a": int((a & ~b).sum()), "only_b": int((~a & b).sum()),
            "overlap": both / either if either else float("nan")}


def soft_label(event_imd, event_imerg, trust: float):
    """Training label that shows doubt when the records disagree.

    trust = 0 uses IMD only. Use for TRAINING only. Always score against real
    0/1 events, separately for each record.
    """
    if not 0 <= trust <= 0.5:
        raise ValueError("trust must be 0 to 0.5: IMD stays the main record")
    return (1 - trust) * np.asarray(event_imd, float) + trust * np.asarray(event_imerg, float)
