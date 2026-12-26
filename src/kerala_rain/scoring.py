"""Score saved predictions against IMD and IMERG separately, with weekly resampling.

Only real yes/no events are used here, never soft labels.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np
import pandas as pd

from .alerts import ALWAYS_ALERT, choose_threshold, episode_loss, min_episodes
from .config import MIN_GATE_EPISODES, SEED, TARGET_MISS_RATE
from .episodes import label_episodes
from .metrics import alert_scores, brier, brier_skill
from .split_features import PLACE, imerg_limits
from .splits import Split

REPEATS = 2000
CHUNK = 25         # repeats handled at once, small enough to stay in the processor cache
ROW = ["target_label", *PLACE]


# ---- what really happened, by each record ----

def add_events(predictions: pd.DataFrame, table: pd.DataFrame, splits: list[Split]) -> pd.DataFrame:
    """Add `imd` and `imerg` events (0 or 1). `imerg` is NaN where the split has no fair IMERG limit."""
    limits = pd.concat([imerg_limits(table, s, mm).assign(evaluate=s.evaluate, threshold_mm=mm)
                        for s in splits for mm in predictions["threshold_mm"].unique()], ignore_index=True)
    out = predictions.merge(table[[*ROW, "imd_max_mm", "imerg_max_mm"]], on=ROW, how="left", validate="many_to_one")
    out = out.merge(limits[[*PLACE, "evaluate", "threshold_mm", "imerg_limit_mm"]], how="left", validate="many_to_one",
                    on=[*PLACE, "evaluate", "threshold_mm"])
    if out[["imd_max_mm", "imerg_max_mm"]].isna().any().any():
        raise ValueError("a prediction has no observed rain")
    out["imd"] = (out["imd_max_mm"] >= out["threshold_mm"]).astype(float)
    out["imerg"] = (out["imerg_max_mm"] >= out["imerg_limit_mm"]).astype(float).where(out["imerg_limit_mm"].notna())
    return out


def add_alerts(rows: pd.DataFrame, alpha: float = TARGET_MISS_RATE, yearly_factor: float = 1.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(rows with an `alert` column, alert levels). Levels use IMD events of the calibration years only.

    `yearly_factor` below 1 gives older years less weight: the newest calibration year weighs 1, the one before
    `yearly_factor`, and so on. With too little weighted evidence the level is "always alert".
    """
    needed = max(MIN_GATE_EPISODES, min_episodes(alpha))
    parts, levels = [], []
    for (mm, model, year), group in rows.groupby(["threshold_mm", "model", "evaluate"]):
        hit = group[(group["role"] == "calibrate") & (group["imd"] == 1)]
        episode = hit["target_label"].map(label_episodes(hit["target_label"]))
        ages = year - 1 - hit["target_label"].dt.year
        weights = (yearly_factor ** ages).groupby(episode).first().to_dict()
        evidence = sum(weights.values())
        level = choose_threshold(hit["chance"], episode, alpha, weights) if evidence >= needed else ALWAYS_ALERT
        parts.append(group.assign(alert=group["chance"] >= level))
        levels.append({"threshold_mm": mm, "model": model, "evaluate": year, "alert_level": level,
                       "calibration_events": len(hit), "calibration_episodes": episode.nunique(),
                       "weighted_evidence": evidence, "evidence_needed": needed, "enough_evidence": evidence >= needed})
    return pd.concat(parts, ignore_index=True), pd.DataFrame(levels)


# ---- resampling whole weeks, all districts together ----

def week_numbers(dates: pd.Series) -> np.ndarray:
    """0, 1, 2... for each calendar week (ISO year and week)."""
    iso = pd.DatetimeIndex(dates).isocalendar()
    return pd.factorize(iso["year"].to_numpy() * 100 + iso["week"].to_numpy(), sort=True)[0]


def block_numbers(dates: pd.Series, weeks: int = 1, start: int = 0) -> np.ndarray:
    """0, 1, 2... for each block of `weeks` calendar weeks, paired inside each year from that season's first week.

    `start` = 1 leaves the first week on its own and pairs from the second. Blocks never join two years.
    """
    iso = pd.DatetimeIndex(dates).isocalendar().reset_index(drop=True).astype(int)
    place = iso["week"] - iso.groupby("year")["week"].transform("min")
    return pd.factorize(iso["year"] * 100 + (place + (weeks - start) % weeks) // weeks, sort=True)[0]


def week_draws(weeks: int, repeats: int = REPEATS, seed: int = SEED) -> np.ndarray:
    """How often each week is drawn, (repeats, weeks). The same draws serve every model, so differences are paired."""
    return np.random.default_rng(seed).multinomial(weeks, np.full(weeks, 1 / weeks), size=repeats)


def weekly_sum(values: np.ndarray, week: np.ndarray, draws: np.ndarray) -> np.ndarray:
    return draws @ np.bincount(week, np.asarray(values, float), draws.shape[1])


def average_precision(p: np.ndarray, y: np.ndarray, week: np.ndarray, draws: np.ndarray) -> np.ndarray:
    """Average precision in every repeat. Same definition as scikit-learn, including ties."""
    order = np.argsort(-p, kind="stable")
    p, y, week = p[order], y[order], week[order]
    last = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]  # tied chances are switched on together
    inside = (week == np.arange(draws.shape[1])[:, None]).astype(float)
    hits_by_week, alerts_by_week = (np.cumsum(inside * v, axis=1)[:, last] for v in (y, 1.0))  # counts so far, week by week
    out = []
    for start in range(0, len(draws), CHUNK):
        weight = draws[start:start + CHUNK].astype(float)
        hits, alerts = weight @ hits_by_week, weight @ alerts_by_week
        with np.errstate(invalid="ignore", divide="ignore"):
            precision = np.where(alerts > 0, hits / alerts, 0.0)
            out.append((np.diff(hits, axis=1, prepend=0) * precision).sum(axis=1) / hits[:, -1])
    return np.concatenate(out)


def interval(values: np.ndarray) -> tuple[float, float]:
    """95% interval. Repeats where the score does not exist (no event drawn) are left out."""
    good = values[np.isfinite(values)]
    return tuple(np.percentile(good, [2.5, 97.5])) if len(good) else (np.nan, np.nan)


def verdict(low: float, high: float) -> str:
    return "clear" if low > 0 or high < 0 else "no clear difference"


# ---- one table ----

def wide(rows: pd.DataFrame, column: str) -> pd.DataFrame:
    """One column per model on identical rows. Refuses models that cover different rows."""
    out = rows.pivot(index=ROW, columns="model", values=column)
    if out.isna().any().any():
        raise ValueError("the models do not cover the same rows")
    return out


def score_group(rows: pd.DataFrame, record: str, references: tuple[str, str], block_weeks: int = 1) -> tuple[list[dict], list[dict]]:
    """(scores by model, paired differences) for one rain limit, one set of evaluated rows and one record.

    Intervals resample blocks of `block_weeks` calendar weeks. The `weeks` count is the number of blocks.
    """
    chance, alert = wide(rows, "chance"), wide(rows, "alert").astype(bool)
    y = wide(rows, record).iloc[:, 0].to_numpy()
    dates = chance.index.to_frame(index=False)
    week = block_numbers(dates["target_label"], block_weeks)
    draws = week_draws(week.max() + 1)
    episode = dates["target_label"].map(label_episodes(dates.loc[y == 1, "target_label"]))
    counts = {"years": ", ".join(str(v) for v in sorted(dates["target_label"].dt.year.unique())), "district_days": len(y),
              "events": int(y.sum()), "episodes": int(episode[y == 1].nunique()), "weeks": len(draws[0]), "event_rate": y.mean()}
    seasons = len(dates.assign(year=dates["target_label"].dt.year).drop_duplicates(["year", *PLACE]))
    errors = {m: weekly_sum((chance[m] - y) ** 2, week, draws) for m in chance}
    precision = {m: average_precision(chance[m].to_numpy(), y, week, np.vstack([np.ones_like(draws[:1]), draws])) for m in chance}
    size = weekly_sum(np.ones(len(y)), week, draws)

    scores = []
    for m in chance:
        p, a = chance[m].to_numpy(), alert[m].to_numpy()
        out = {"model": m, **counts, "brier": brier(p, y)}
        for name, ref in zip(("climatology", "corrected"), references, strict=True):
            out[f"skill_vs_{name}"] = brier_skill(p, y, chance[ref])
            out[f"skill_vs_{name}_low"], out[f"skill_vs_{name}_high"] = interval(1 - errors[m] / errors[ref])
        out["average_precision"] = precision[m][0]
        out["average_precision_low"], out["average_precision_high"] = interval(precision[m][1:])
        plain = alert_scores(a, y)
        hit, miss, false = (weekly_sum(v, week, draws) for v in (a & (y == 1), ~a & (y == 1), a & (y == 0)))
        with np.errstate(invalid="ignore", divide="ignore"):
            repeats = {"miss_rate": miss / (hit + miss), "false_alarm_ratio": false / (hit + false), "csi": hit / (hit + miss + false)}
        for name, values in repeats.items():
            out[name] = plain[name]
            out[f"{name}_low"], out[f"{name}_high"] = interval(values)
        real = y == 1
        out["miss_rate_by_episode"] = episode_loss(a[real].astype(float), episode[real], 0.5).mean() if real.any() else np.nan
        scores.append(out | {"alerts": plain["alerts"], "alerts_per_district_season": plain["alerts"] / seasons})

    pairs = []
    names = list(chance)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            low, high = interval((errors[a] - errors[b]) / size)
            ap_low, ap_high = interval(precision[a][1:] - precision[b][1:])
            pairs.append({"model_a": a, "model_b": b, "brier_a_minus_b": brier(chance[a], y) - brier(chance[b], y),
                          "brier_low": low, "brier_high": high, "brier_verdict": verdict(low, high),
                          "ap_a_minus_b": precision[a][0] - precision[b][0], "ap_low": ap_low, "ap_high": ap_high,
                          "ap_verdict": verdict(ap_low, ap_high)})
    return scores, pairs


Scope = tuple[str, Callable[[pd.DataFrame], pd.Series]]


def record_views(rows: pd.DataFrame) -> Iterator[tuple[str, str, pd.DataFrame]]:
    """(name, event column, rows). IMD is shown again on IMERG's rows when some have no fair IMERG limit."""
    fair = rows["imerg"].notna()
    yield "IMD", "imd", rows
    if not fair.all():
        yield "IMD, same rows as IMERG", "imd", rows[fair]
    yield "IMERG", "imerg", rows[fair]


def score_all(rows: pd.DataFrame, scopes: list[Scope], references: tuple[str, str], block_weeks: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every rain limit, scope and record. `rows` must be evaluated-year rows with events and alerts."""
    if not (rows["role"] == "evaluate").all():
        raise ValueError("calibration years must not be scored")
    scores, pairs = [], []
    for mm, by_limit in rows.groupby("threshold_mm"):
        for scope, pick in scopes:
            for name, column, view in record_views(by_limit[pick(by_limit)]):
                keys = {"threshold_mm": mm, "scope": scope, "record": name}
                one, two = score_group(view, column, references, block_weeks)
                scores += [keys | s for s in one]
                pairs += [keys | p for p in two]
    return pd.DataFrame(scores), pd.DataFrame(pairs)


def misses_by_agreement(rows: pd.DataFrame) -> pd.DataFrame:
    """Share of events without an alert when both records show the event, and when only one does."""
    fair = rows[rows["imerg"].notna()]
    kinds = {"both records": (fair["imd"] == 1) & (fair["imerg"] == 1), "IMD only": (fair["imd"] == 1) & (fair["imerg"] == 0),
             "IMERG only": (fair["imd"] == 0) & (fair["imerg"] == 1)}
    parts = []
    for kind, mask in kinds.items():
        hit = fair[mask]
        dates = hit.groupby("threshold_mm")["target_label"].agg(lambda d: label_episodes(d).nunique()).rename("episodes")
        got = hit.groupby(["threshold_mm", "model"])["alert"].agg(events="size", missed=lambda a: int((~a).sum())).reset_index()
        parts.append(got.join(dates, on="threshold_mm").assign(event_seen_by=kind))
    out = pd.concat(parts, ignore_index=True)
    return out.assign(miss_rate=out["missed"] / out["events"])
