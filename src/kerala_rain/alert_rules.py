"""Compare alert rules (yes or no) on the same rows, with intervals from blocks of 1 or 2 weeks.

`scoring.py` judges probabilities. This file judges alerts, so that several alert levels of one model
can be compared with each other and with simple rules.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .alerts import episode_loss
from .episodes import label_episodes
from .metrics import relative_value
from .scoring import (
    block_numbers,
    interval,
    record_views,
    verdict,
    week_draws,
    weekly_sum,
)
from .split_features import PLACE

ROW = ["target_label", *PLACE]
MEASURES = ("miss_rate_by_episode", "miss_rate", "false_alarm_ratio", "csi", "alerts_per_district_season", "false_alarms_per_district_season")
BLOCK_WEEKS = (1, 2)


def measure(alert: np.ndarray, y: np.ndarray, episode: np.ndarray, block: np.ndarray, draws: np.ndarray, season_days: float) -> dict[str, np.ndarray]:
    """Every measure in every repeat. An episode belongs to the block it starts in, so none is ever cut."""
    real = y == 1
    hit, miss, false = (weekly_sum(v, block, draws) for v in (alert & real, ~alert & real, alert & ~real))
    size = weekly_sum(np.ones(len(y)), block, draws)
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        if real.any():
            starts = pd.Series(block[real]).groupby(episode[real]).min().to_numpy()
            lost = episode_loss(alert[real].astype(float), episode[real], 0.5)
            out["miss_rate_by_episode"] = weekly_sum(lost, starts, draws) / weekly_sum(np.ones(len(lost)), starts, draws)
        else:
            out["miss_rate_by_episode"] = np.full(len(draws), np.nan)
        out |= {"miss_rate": miss / (hit + miss), "false_alarm_ratio": false / (hit + false), "csi": hit / (hit + miss + false),
                "alerts_per_district_season": (hit + false) / size * season_days, "false_alarms_per_district_season": false / size * season_days}
    return out


def score_rules(rows: pd.DataFrame, record: str, pairs: Sequence[tuple[str, str]] = ()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(scores per rule, differences a minus b) for one rain limit and one record.

    `rows` holds one line per rule, district and day, with `alert`. Each interval is given twice, for 1-week and
    2-week blocks. The same draws serve every rule, so differences are paired.
    """
    alerts = rows.pivot(index=ROW, columns="rule", values="alert")
    if alerts.isna().any().any():
        raise ValueError("the rules do not cover the same rows")
    y = rows.pivot(index=ROW, columns="rule", values=record).iloc[:, 0].to_numpy()
    dates = alerts.index.to_frame(index=False)
    episode = dates["target_label"].map(label_episodes(dates.loc[y == 1, "target_label"])).to_numpy()
    seasons = len(dates.assign(year=dates["target_label"].dt.year).drop_duplicates(["year", *PLACE]))
    counts = {"district_days": len(y), "events": int(y.sum()), "episodes": len(np.unique(episode[y == 1]))}
    scores = {rule: {"rule": rule, **counts} for rule in alerts}
    changes = {pair: {"rule_a": pair[0], "rule_b": pair[1], **counts} for pair in pairs}
    for weeks in BLOCK_WEEKS:
        block = block_numbers(dates["target_label"], weeks)
        blocks = block.max() + 1
        draws = np.vstack([np.ones((1, blocks), int), week_draws(blocks)])  # the first line is the real data
        values = {rule: measure(alerts[rule].to_numpy(bool), y, episode, block, draws, len(y) / seasons) for rule in alerts}
        for name in MEASURES:
            for rule, one in scores.items():
                v = values[rule][name]
                one[name] = v[0]
                one[f"{name}_low_{weeks}w"], one[f"{name}_high_{weeks}w"] = interval(v[1:])
            for (a, b), one in changes.items():
                v = values[a][name] - values[b][name]
                one[name] = v[0]
                low, high = interval(v[1:])
                one |= {f"{name}_low_{weeks}w": low, f"{name}_high_{weeks}w": high, f"{name}_verdict_{weeks}w": verdict(low, high)}
    return pd.DataFrame(scores.values()), pd.DataFrame(changes.values())


def wider(row: pd.Series, name: str) -> tuple[float, float]:
    """The wider of the 1-week and 2-week intervals."""
    both = [(row[f"{name}_low_{w}w"], row[f"{name}_high_{w}w"]) for w in BLOCK_WEEKS]
    return max(both, key=lambda ends: ends[1] - ends[0])


def against_target(measured: float, low: float, target: float) -> str:
    if measured <= target:
        return "at or below target"
    return "clearly above target" if low > target else "above target, but not clearly"


def prefer_recency(equal: pd.Series, recent: pd.Series, change: pd.Series, target: float) -> bool:
    """The rule in docs/DECISIONS.md. `change` is recency minus equal. Both block lengths must agree."""
    if equal["miss_rate_by_episode"] > target:
        name = "miss_rate_by_episode"
    elif recent["miss_rate_by_episode"] <= target:
        name = "false_alarm_ratio"
    else:
        return False
    return all(change[f"{name}_high_{w}w"] < 0 for w in BLOCK_WEEKS)


def value_by_cost(rows: pd.DataFrame, costs: Sequence[float]) -> pd.DataFrame:
    """Relative value of each fixed alert rule, against each record."""
    return pd.DataFrame([{"record": name, "rule": rule, "cost_loss": c, "relative_value": relative_value(one["alert"], one[column], c)}
                         for name, column, view in record_views(rows) for rule, one in view.groupby("rule") for c in costs])
