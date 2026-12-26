"""Three ways to set the "Strong signal" level, and the rule that picks one. Added after the final test.

A Strong signal is a higher chance of the same 64.5 mm event, not heavier rain. These are project signals, not IMD
warnings. The methods and the rule were recorded in docs/DECISIONS.md before any level was worked out.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from .alert_rules import BLOCK_WEEKS
from .episodes import label_episodes
from .split_features import PLACE

FIXED, LIMITED, HALF_RIGHT = "A, fixed chance", "B, limited days", "C, half must be right"
METHODS = (FIXED, LIMITED, HALF_RIGHT)  # simplest first
FIXED_CHANCE = 0.5
MAX_DAYS = 10
MAX_FALSE_SHARE = 0.5
MIN_SIGNALS = 20
MIN_HIT_EPISODES = 10
STEPS = tuple(k / 20 for k in range(1, 20))  # 5%, 10%, ... 95%
NEVER = np.inf


def district_seasons(rows: pd.DataFrame) -> int:
    return len(rows.assign(year=rows["target_label"].dt.year).drop_duplicates(["year", *PLACE]))


def limited_level(chance: Sequence[float], seasons: int, max_days: float = MAX_DAYS) -> float:
    """Lowest chance, among those seen, that gives at most `max_days` signals per district per season."""
    p = np.asarray(chance, float)
    values, counts = np.unique(p, return_counts=True)
    signals = counts[::-1].cumsum()[::-1]  # rows at or above each value
    good = values[signals <= max_days * seasons]
    return float(good[0]) if len(good) else NEVER


def half_right_level(chance: Sequence[float], event: Sequence[float]) -> float:
    """Lowest step where at most half the signals are false, there and at every higher step with enough signals."""
    p, y = np.asarray(chance, float), np.asarray(event, float)
    best = NEVER
    for step in reversed(STEPS):
        on = p >= step
        if on.sum() < MIN_SIGNALS:
            continue
        if 1 - y[on].mean() > MAX_FALSE_SHARE:
            break
        best = step
    return best


def strong_level(method: str, rows: pd.DataFrame, signal_level: float) -> float:
    """Level from `rows` (chance, imd, target_label, place). Never below the Signal level."""
    if rows[["chance", "imd"]].isna().any().any():
        raise ValueError("missing chance or event")
    if method == FIXED:
        level = FIXED_CHANCE
    elif method == LIMITED:
        level = limited_level(rows["chance"], district_seasons(rows))
    elif method == HALF_RIGHT:
        level = half_right_level(rows["chance"], rows["imd"])
    else:
        raise ValueError(f"unknown method: {method}")
    return max(level, signal_level)


def episodes_hit(rows: pd.DataFrame, event: str = "imd") -> int:
    """Rain episodes that contain at least one correct signal."""
    real = rows[rows[event] == 1]
    return int(real["target_label"].map(label_episodes(real["target_label"]))[real["alert"]].nunique())


def passes(false_alarm_ratio: float, hit_episodes: int) -> bool:
    """A method with no signals has no false alarm ratio, and does not pass."""
    return bool(false_alarm_ratio <= MAX_FALSE_SHARE and hit_episodes >= MIN_HIT_EPISODES)


def pick_method(passed: Mapping[str, bool], changes: pd.DataFrame) -> str | None:
    """The recorded rule. `changes` holds later minus earlier method, as `rule_a` minus `rule_b`."""
    pick = None
    for method in METHODS:
        if not passed[method]:
            continue
        if pick is None:
            pick = method
            continue
        row = changes[(changes["rule_a"] == method) & (changes["rule_b"] == pick)]
        if len(row) != 1:
            raise ValueError(f"need exactly one comparison of {method} with {pick}")
        if all(row.iloc[0][f"miss_rate_by_episode_high_{w}w"] < 0 for w in BLOCK_WEEKS):
            pick = method
    return pick
