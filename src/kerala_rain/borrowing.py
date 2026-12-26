"""Phase 6: agreement-aware labels (switch A) and safe borrowing (switch B). SPEC section 6.

Every version shares the same rows, inputs and settings. Only the training labels and the
training weights differ. Borrowing by similarity is published work (Hamill and others;
Lerch and Baran, 2017), not ours.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .baselines import (
    FULL_LOGISTIC,
    LGBM_FEATURES,
    LGBM_SETTINGS,
    LIGHTGBM,
    LOGISTIC_SETTINGS,
    WEAK_PENALTY,
    events,
    lightgbm_options,
    log_odds,
    require_enough_events,
)
from .metrics import brier
from .split_features import PLACE, imerg_limits, similarity_weights, training_rows
from .splits import DEV_YEARS, Split
from .truth import soft_label

KINDS = (FULL_LOGISTIC, LIGHTGBM)
TRUSTS, TAUS = (0.25, 0.5), (0.5, 1.0, 2.0)


@dataclass(frozen=True)
class Version:
    name: str
    trust: float = 0.0         # 0 = IMD labels only
    tau: float | None = None   # None = Kerala only; infinity = every district counts equally
    pretest: bool = True       # False = borrow whatever the held-out years say


NEITHER, EQUAL = "neither", "all 33 equal"
VERSIONS = (
    Version(NEITHER),
    *(Version(f"A trust {t:g}", trust=t) for t in TRUSTS),
    *(Version(f"B tau {tau:g}", tau=tau) for tau in TAUS),
    *(Version(f"A+B trust {t:g} tau {tau:g}", trust=t, tau=tau) for t in TRUSTS for tau in TAUS),
    Version(EQUAL, tau=np.inf, pretest=False),
)
Predictor = Callable[[pd.DataFrame], np.ndarray]


# ---- what each version changes: labels and weights, from training years only ----

def training_labels(table: pd.DataFrame, split: Split, limit_mm: float, trust: float) -> tuple[np.ndarray, list[str]]:
    """(label for each training row, districts that use IMD alone because no fair IMERG limit exists)."""
    rows = training_rows(table, split)
    imd = events(rows, limit_mm).astype(float)
    if trust == 0:
        return imd, []
    limits = imerg_limits(table, split, limit_mm).set_index(PLACE)["imerg_limit_mm"]
    limit = limits.reindex(pd.MultiIndex.from_frame(rows[PLACE])).to_numpy()
    imerg = np.where(np.isnan(limit), imd, rows["imerg_max_mm"].to_numpy() >= limit)
    return soft_label(imd, imerg, trust), sorted(limits.index[limits.isna()].get_level_values("district"))


def training_weights(table: pd.DataFrame, split: Split, tau: float) -> np.ndarray:
    """Weight for each training row: 1 in Kerala, less in helper districts that differ from it."""
    weight = similarity_weights(table, split, tau)["weight"]
    return weight.reindex(pd.MultiIndex.from_frame(training_rows(table, split)[PLACE])).to_numpy()


# ---- one model fit ----

def two_copies(x: pd.DataFrame, label: np.ndarray, weight: np.ndarray) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """A label of 0.75 becomes a yes with weight 0.75 and a no with weight 0.25. The loss is the same."""
    yes, no = label > 0, label < 1
    return (pd.concat([x[yes], x[no]]), np.r_[np.ones(yes.sum()), np.zeros(no.sum())],
            np.r_[(weight * label)[yes], (weight * (1 - label))[no]])


def fit_weighted(kind: str, setting: str, rows: pd.DataFrame, label: np.ndarray, weight: np.ndarray, extra: Sequence[str] = ()) -> Predictor:
    """Both models take labels between 0 and 1. LightGBM's cross-entropy does so directly."""
    if kind == LIGHTGBM:
        columns = [*LGBM_FEATURES[LGBM_SETTINGS[setting]["features"]], *extra]
        tree = LGBMRegressor(objective="cross_entropy", **lightgbm_options(setting)).fit(rows[columns], label, sample_weight=weight)
        return lambda new: tree.predict(new[columns])
    features, penalty = LOGISTIC_SETTINGS[setting]
    columns = [*LGBM_FEATURES[features], *extra]
    x, y, w = two_copies(rows[columns], label, weight)
    line = make_pipeline(StandardScaler(), LogisticRegression(alpha=penalty, max_iter=1000))
    line.fit(x, y, standardscaler__sample_weight=w, logisticregression__sample_weight=w)
    return lambda new: line.predict_proba(new[columns])[:, 1]


def fit_version(table: pd.DataFrame, split: Split, limit_mm: float, kind: str, setting: str, trust: float, tau: float | None,
                extra: Sequence[str] = ()) -> tuple[Predictor, list[str]]:
    if tau is None:
        table = table[table["state"] == "Kerala"]
    label, imd_only = training_labels(table, split, limit_mm, trust)
    rows = training_rows(table, split)
    weight = np.ones(len(rows)) if tau is None else training_weights(table, split, tau)
    return fit_weighted(kind, setting, rows, label, weight, extra), imd_only


def held_out_chances(table: pd.DataFrame, split: Split, *how, extra: Sequence[str] = ()) -> np.ndarray:
    """Kerala chances for each training year. Labels, weights and model never see that year."""
    kerala = training_rows(table[table["state"] == "Kerala"], split)
    out = np.full(len(kerala), np.nan)
    for year in split.train:
        rest = replace(split, train=tuple(y for y in split.train if y != year))
        here = (kerala["year"] == year).to_numpy()
        out[here] = fit_version(table, rest, *how, extra=extra)[0](kerala[here])
    return out


# ---- one split, every version that shares a trust ----

def run_trust(table: pd.DataFrame, split: Split, limit_mm: float, kind: str, setting: str, versions: Sequence[Version],
              extra: Sequence[str] = ()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(Kerala predictions for calibration and evaluated years, log with the pretest). `table` holds all 33 districts."""
    if split.evaluate not in DEV_YEARS:
        raise PermissionError("2010-2019 is locked until Phase 8")
    (trust,) = {v.trust for v in versions}
    kerala = table[table["state"] == "Kerala"]
    train = training_rows(kerala, split)
    y = events(train, limit_mm)
    require_enough_events(train, y)
    rows = kerala[kerala["year"].isin([*split.calibrate, split.evaluate])]
    common = {"evaluate": split.evaluate, "threshold_mm": limit_mm, "kind": kind}
    parts, log = [], []
    alone = held_out_chances(table, split, limit_mm, kind, setting, trust, None, extra=extra)
    for v in versions:
        guess = alone if v.tau is None else held_out_chances(table, split, limit_mm, kind, setting, trust, v.tau, extra=extra)
        score, score_alone = brier(guess, y), brier(alone, y)
        borrow = v.tau is not None and (not v.pretest or score < score_alone)
        used = guess if borrow else alone
        model, imd_only = fit_version(table, split, limit_mm, kind, setting, trust, v.tau if borrow else None, extra=extra)
        calibration = LogisticRegression(alpha=WEAK_PENALTY, max_iter=1000).fit(log_odds(used), y)
        plain = model(rows)
        out = rows[["init_date", "target_label", "year", *PLACE]].copy()
        out["role"] = np.where(out["year"] == split.evaluate, "evaluate", "calibrate")
        parts.append(out.assign(**common, model=v.name, chance=calibration.predict_proba(log_odds(plain))[:, 1], chance_uncalibrated=plain))
        log.append(common | {"model": v.name, "setting": setting, "held_out_brier": score, "held_out_brier_kerala_alone": score_alone,
                             "borrowed": borrow, "calibration_intercept": calibration.intercept_[0], "calibration_slope": calibration.coef_[0, 0],
                             "imd_label_only": "; ".join(imd_only)})
    return pd.concat(parts, ignore_index=True), pd.DataFrame(log)


def put_in_order(predictions: pd.DataFrame) -> pd.DataFrame:
    """Last step, after calibration: a higher rain limit never gets a higher chance. `chance_before_order` keeps the old value."""
    key = ["kind", "model", "evaluate", "target_label", *PLACE]
    wide = predictions.pivot(index=key, columns="threshold_mm", values="chance")
    if wide.isna().any().any():
        raise ValueError("a rain limit is missing for some rows")
    ordered = wide.sort_index(axis=1).cummin(axis=1).stack().rename("ordered")
    out = predictions.join(ordered, on=[*key, "threshold_mm"])
    return out.rename(columns={"chance": "chance_before_order", "ordered": "chance"})
