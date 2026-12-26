"""Values learned from training years. Calculate them again inside every split.

Each function takes the whole table and a Split, and picks the training years itself,
so calibration and evaluated years cannot slip in. Nothing here is stored in the model table.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .model_table import TAGS, TERRAIN
from .splits import Split
from .truth import MAX_EVENT_RATIO, matched_threshold

PLACE = ["state", "district"]
SEASON_DAYS = 122          # 1 June to 30 September
CLIMATOLOGY_HALF_DAYS = 15
DESCRIPTIONS = (*TERRAIN, "rain_mean_mm", "rain_p95_mm")


def training_rows(table: pd.DataFrame, split: Split) -> pd.DataFrame:
    """Rows of the split's training years. Refuses a table that lacks one of them."""
    if set(split.train) & {*split.calibrate, split.evaluate}:
        raise ValueError("training years overlap the calibration or evaluated years")
    rows = table[table["year"].isin(split.train)]
    absent = set(split.train) - set(rows["year"])
    if absent:
        raise ValueError(f"training years missing from the table: {sorted(absent)}")
    return rows


def event_rates(rows: pd.DataFrame, limit_mm: float) -> pd.DataFrame:
    """Usual IMD event rate in the given rows: one row per district, one column per season day (1 to 122).

    Uses every day within 15 days of that point in the season. Pass training rows only.
    """
    grouped = rows.groupby([*PLACE, "season_day"])[f"imd_event_{TAGS[limit_mm]}"].agg(["sum", "count"])
    days = np.arange(1, SEASON_DAYS + 1)
    near = (np.abs(days[:, None] - days[None, :]) <= CLIMATOLOGY_HALF_DAYS).astype(float)
    events, total = (grouped[k].unstack(fill_value=0).reindex(columns=days, fill_value=0) for k in ("sum", "count"))
    return (events @ near).div(total @ near).set_axis(days, axis=1)


def climatology(table: pd.DataFrame, split: Split, limit_mm: float) -> pd.DataFrame:
    """`event_rates` from the split's training years."""
    return event_rates(training_rows(table, split), limit_mm)


def rain_descriptions(table: pd.DataFrame, split: Split) -> pd.DataFrame:
    """Mean and 95th percentile of the IMD district value, June to September, by district."""
    rain = training_rows(table, split).groupby(PLACE)["imd_max_mm"]
    return pd.DataFrame({"rain_mean_mm": rain.mean(), "rain_p95_mm": rain.quantile(0.95)})


def scaling(table: pd.DataFrame, split: Split, columns: Sequence[str]) -> pd.DataFrame:
    """Mean and standard deviation of each column. Use as (x - mean) / sd on any rows."""
    rows = training_rows(table, split)[list(columns)]
    out = pd.DataFrame({"mean": rows.mean(), "sd": rows.std(ddof=0)})
    if not (out["sd"] > 0).all():
        raise ValueError(f"cannot scale constant or empty columns: {list(out.index[~(out['sd'] > 0)])}")
    return out


def similarity_weights(table: pd.DataFrame, split: Split, tau: float) -> pd.DataFrame:
    """SPEC section 6, switch B, steps 2-4: distance to the closest Kerala district, and the weight.

    The five descriptions are standardised over the districts in the table, then compared by
    straight-line distance. This idea is published work (Hamill and others; Lerch and Baran), not ours.
    """
    if tau <= 0:
        raise ValueError("tau must be above 0")
    place = training_rows(table, split).groupby(PLACE)[list(TERRAIN)].first().join(rain_descriptions(table, split))
    place = place[list(DESCRIPTIONS)]
    z = (place - place.mean()) / place.std(ddof=0)
    kerala = z.loc[["Kerala"]]
    gaps = np.sqrt(((z.to_numpy()[:, None, :] - kerala.to_numpy()[None, :, :]) ** 2).sum(axis=2))
    distance = gaps.min(axis=1)
    out = pd.DataFrame({"closest_kerala": kerala.index.get_level_values("district")[gaps.argmin(axis=1)],
                        "distance": distance, "weight": np.exp(-(distance**2) / (2 * tau**2))}, index=z.index)
    return out


def imerg_limits(table: pd.DataFrame, split: Split, limit_mm: float) -> pd.DataFrame:
    """Fair IMERG limit for each district. NaN limits stay listed, with the reason."""
    out = []
    for (state, district), rows in training_rows(table, split).groupby(PLACE):
        imd, imerg = rows["imd_max_mm"].to_numpy(), rows["imerg_max_mm"].to_numpy()
        limit, events = matched_threshold(imd, imerg, limit_mm), int((imd >= limit_mm).sum())
        reason = "" if np.isfinite(limit) else (
            "no IMD event in training" if events == 0 else f"limit 0 mm or less, or over {MAX_EVENT_RATIO} times the IMD events")
        out.append({"state": state, "district": district, "imerg_limit_mm": limit, "imd_events": events,
                    "imerg_events": int((imerg >= limit).sum()) if np.isfinite(limit) else pd.NA, "reason": reason})
    return pd.DataFrame(out)
