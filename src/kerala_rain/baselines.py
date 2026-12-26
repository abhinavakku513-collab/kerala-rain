"""The five baselines in SPEC section 6, behind one interface: fit(train), predict(rows).

`train` and `rows` are rows of the model table. A model sees only the rows it is given, so
nothing can be learned from calibration or evaluated years. Training uses IMD events only.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache
from itertools import product
from typing import Protocol

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import MIN_GATE_EPISODES, SEED
from .csgd import SimplifiedCSGD
from .episodes import label_episodes
from .metrics import brier
from .model_table import FEATURES, TABLE_FILE, TAGS
from .split_features import PLACE, event_rates, training_rows
from .splits import DEV_YEARS, Split, refuse_locked

CLIMATOLOGY, RAW, CORRECTED, CSGD, LIGHTGBM = "climatology", "raw forecast", "corrected forecast", "simplified CSGD", "LightGBM"
MODELS = (CLIMATOLOGY, RAW, CORRECTED, CSGD, LIGHTGBM)
FULL_LOGISTIC = "full logistic"  # added after the first comparison: logistic regression with the inputs LightGBM gets
ENSEMBLE = ("fc2_mean_mm", "fc2_spread_mm")
WEAK_PENALTY = 0.001       # logistic regression `alpha`: close to 0 means almost no penalty
MIN_CHANCE = 1e-4          # keeps the log-odds finite
MIN_TRAIN_EPISODES = MIN_GATE_EPISODES


class TooFewEvents(ValueError):
    """The training rows cannot support a fitted model."""


class Forecaster(Protocol):
    def fit(self, train: pd.DataFrame) -> Forecaster: ...
    def predict(self, rows: pd.DataFrame) -> np.ndarray: ...


Factory = Callable[[], Forecaster]


def load_development_rows(helpers: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(Kerala rows of 2000-2009, dropped rows), with the 19 helper districts too if asked. The locked test years are never read from disk.

    Rows without the previous day's forecast are dropped for every model, because some
    LightGBM settings use it and all models must be compared on the same rows.
    """
    return load_rows(DEV_YEARS, helpers)


def load_rows(years: Sequence[int], helpers: bool = False, unlocked: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The same for any years. Test years are refused unless `unlocked`, which only final_test.py passes."""
    refuse_locked(years, unlocked)
    table = pd.read_parquet(TABLE_FILE, filters=[("year", "in", list(years))])
    if not helpers:
        table = table[table["state"] == "Kerala"].reset_index(drop=True)
    gone = table.isna().any(axis=1)
    return table[~gone].reset_index(drop=True), table[gone].reset_index(drop=True)


def events(rows: pd.DataFrame, limit_mm: float) -> np.ndarray:
    return rows[f"imd_event_{TAGS[limit_mm]}"].to_numpy()


# ---- the five models ----

class Climatology:
    def __init__(self, limit_mm: float):
        self.limit_mm = limit_mm

    def fit(self, train: pd.DataFrame) -> Climatology:
        self.rates = event_rates(train, self.limit_mm).stack()
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        out = self.rates.reindex(pd.MultiIndex.from_frame(rows[[*PLACE, "season_day"]])).to_numpy()
        if np.isnan(out).any():
            raise ValueError("a district or day has no climatology")
        return out


class RawForecast:
    """Share of the 5 members at or above the limit. Nothing is learned."""

    def __init__(self, limit_mm: float):
        self.column = f"fc2_members_{TAGS[limit_mm]}"

    def fit(self, train: pd.DataFrame) -> RawForecast:
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return rows[self.column].to_numpy() / 5


class CorrectedForecast:
    penalty = WEAK_PENALTY

    def __init__(self, limit_mm: float, extra: Sequence[str] = ()):
        self.limit_mm, self.columns = limit_mm, [*ENSEMBLE, *extra]

    def fit(self, train: pd.DataFrame) -> CorrectedForecast:
        self.model = make_pipeline(StandardScaler(), LogisticRegression(alpha=self.penalty, max_iter=1000))
        self.model.fit(train[self.columns], events(train, self.limit_mm))
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(rows[self.columns])[:, 1]


@lru_cache(maxsize=64)
def fit_csgd(*columns: bytes) -> SimplifiedCSGD:
    """One slow fit serves every rain limit, so the same training rows are fitted only once."""
    return SimplifiedCSGD().fit(*(np.frombuffer(c) for c in columns))


class CSGDForecast:
    def __init__(self, limit_mm: float):
        self.limit_mm = limit_mm

    def fit(self, train: pd.DataFrame) -> CSGDForecast:
        self.model = fit_csgd(*(train[c].to_numpy("f8").tobytes() for c in (*ENSEMBLE, "imd_max_mm")))
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return self.model.chance(*(rows[c] for c in ENSEMBLE), self.limit_mm)


LGBM_FEATURES = {
    "today": (*FEATURES["forecast"], *FEATURES["observed"], *FEATURES["place_and_season"]),
    "today+previous": tuple(name for group in FEATURES.values() for name in group),
}
# 12 settings: 2 feature sets x 2 tree sizes x 3 numbers of trees
LGBM_SETTINGS = {f"{f}, {leaves} leaves, {trees} trees": {"features": f, "num_leaves": leaves, "n_estimators": trees}
                 for f, leaves, trees in product(LGBM_FEATURES, (4, 8), (100, 200, 400))}


def lightgbm_options(setting: str) -> dict:
    size = {k: v for k, v in LGBM_SETTINGS[setting].items() if k != "features"}
    return size | {"learning_rate": 0.03, "min_child_samples": 100, "reg_lambda": 10.0, "subsample": 0.8, "subsample_freq": 1,
                   "colsample_bytree": 0.7, "random_state": SEED, "deterministic": True, "force_row_wise": True, "n_jobs": 1, "verbose": -1}


class LightGBMForecast:
    def __init__(self, limit_mm: float, setting: str, extra: Sequence[str] = ()):
        self.limit_mm, self.setting = limit_mm, setting
        self.columns = [*LGBM_FEATURES[LGBM_SETTINGS[setting]["features"]], *extra]

    def fit(self, train: pd.DataFrame) -> LightGBMForecast:
        self.model = LGBMClassifier(**lightgbm_options(self.setting))
        self.model.fit(train[self.columns], events(train, self.limit_mm))
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(rows[self.columns])[:, 1]


# 8 settings: the same 2 feature sets x 4 penalties, because many of these inputs repeat each other
LOGISTIC_SETTINGS = {f"{f}, penalty {penalty}": (f, penalty) for f, penalty in product(LGBM_FEATURES, (1, 10, 100, 1000))}


class FullLogistic(CorrectedForecast):
    """Same inputs as LightGBM, but each one can only push the log-odds up or down in a straight line."""

    def __init__(self, limit_mm: float, setting: str, extra: Sequence[str] = ()):
        features, self.penalty = LOGISTIC_SETTINGS[setting]
        self.limit_mm, self.columns = limit_mm, [*LGBM_FEATURES[features], *extra]


# ---- calibration inside the training years ----

def held_out(factory: Factory, train: pd.DataFrame) -> np.ndarray:
    """Predict each training year with a model fitted on the other training years."""
    out = np.full(len(train), np.nan)
    for year in sorted(train["year"].unique()):
        left_out = (train["year"] == year).to_numpy()
        out[left_out] = factory().fit(train[~left_out]).predict(train[left_out])
    return out


def require_enough_events(train: pd.DataFrame, y: np.ndarray) -> None:
    episodes = label_episodes(train.loc[y == 1, "target_label"]).nunique()
    if episodes < MIN_TRAIN_EPISODES:
        raise TooFewEvents(f"{y.sum()} events in {episodes} episodes; {MIN_TRAIN_EPISODES} episodes needed")
    if any(y[(train["year"] != year).to_numpy()].sum() == 0 for year in train["year"].unique()):
        raise TooFewEvents("a held-out fold has no event left to fit on")


def log_odds(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, MIN_CHANCE, 1 - MIN_CHANCE)
    return np.log(p / (1 - p))[:, None]


class Calibrated:
    """Logistic calibration fitted on year-by-year held-out predictions (SPEC section 6, step 7).

    With several candidate settings, the lowest held-out Brier score picks one first. Both
    steps use training years only, so the evaluated year influences neither.
    """

    def __init__(self, limit_mm: float, candidates: dict[str, Factory]):
        self.limit_mm, self.candidates = limit_mm, candidates

    def fit(self, train: pd.DataFrame) -> Calibrated:
        y = events(train, self.limit_mm)
        require_enough_events(train, y)
        guesses = {name: held_out(factory, train) for name, factory in self.candidates.items()}
        self.scores = {name: brier(p, y) for name, p in guesses.items()}
        self.chosen = min(self.scores, key=self.scores.get)
        self.calibration = LogisticRegression(alpha=WEAK_PENALTY, max_iter=1000).fit(log_odds(guesses[self.chosen]), y)
        self.model = self.candidates[self.chosen]().fit(train)
        return self

    def uncalibrated(self, rows: pd.DataFrame) -> np.ndarray:
        return self.model.predict(rows)

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return self.calibration.predict_proba(log_odds(self.uncalibrated(rows)))[:, 1]


def make_model(name: str, limit_mm: float, extra: Sequence[str] = ()) -> Forecaster:
    """Climatology and the raw forecast stay as they are: calibrating them would make them other models.

    `extra` adds feature columns. Only the canary test uses it.
    """
    if extra and name not in (CORRECTED, LIGHTGBM, FULL_LOGISTIC):
        raise ValueError(f"{name} takes no extra features")
    if name == CLIMATOLOGY:
        return Climatology(limit_mm)
    if name == RAW:
        return RawForecast(limit_mm)
    candidates: dict[str, dict[str, Factory]] = {
        CORRECTED: {"mean and spread": lambda: CorrectedForecast(limit_mm, extra)},
        CSGD: {"mean and spread": lambda: CSGDForecast(limit_mm)},
        LIGHTGBM: {s: (lambda s=s: LightGBMForecast(limit_mm, s, extra)) for s in LGBM_SETTINGS},
        FULL_LOGISTIC: {s: (lambda s=s: FullLogistic(limit_mm, s, extra)) for s in LOGISTIC_SETTINGS},
    }
    return Calibrated(limit_mm, candidates[name])


# ---- one split ----

def run_split(table: pd.DataFrame, split: Split, limit_mm: float, name: str,
              extra: Sequence[str] = (), unlocked: bool = False) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """(predictions for calibration and evaluated years, fit log, setting scores) for one model."""
    refuse_locked([split.evaluate], unlocked)
    train = training_rows(table, split)
    rows = table[table["year"].isin([*split.calibrate, split.evaluate])]
    y = events(train, limit_mm)
    log = {"evaluate": split.evaluate, "threshold_mm": limit_mm, "model": name, "train_years": f"{split.train[0]}-{split.train[-1]}",
           "train_events": int(y.sum()), "train_episodes": label_episodes(train.loc[y == 1, "target_label"]).nunique(),
           "fallback": "", "setting": "", "calibration_intercept": np.nan, "calibration_slope": np.nan}
    settings = pd.DataFrame()
    model = make_model(name, limit_mm, extra)
    try:
        model.fit(train)
    except TooFewEvents as reason:
        log["fallback"] = f"climatology used: {reason}"
        model = Climatology(limit_mm).fit(train)
    if isinstance(model, Calibrated):
        log |= {"setting": model.chosen, "calibration_intercept": model.calibration.intercept_[0],
                "calibration_slope": model.calibration.coef_[0, 0]}
        settings = pd.DataFrame({"evaluate": split.evaluate, "threshold_mm": limit_mm, "model": name,
                                 "setting": list(model.scores), "held_out_brier": list(model.scores.values())})
        settings["chosen"] = settings["setting"] == model.chosen
    out = rows[["init_date", "target_label", "year", "state", "district"]].copy()
    out["role"] = np.where(out["year"] == split.evaluate, "evaluate", "calibrate")
    out = out.assign(evaluate=split.evaluate, threshold_mm=limit_mm, model=name, chance=model.predict(rows))
    out["chance_uncalibrated"] = model.uncalibrated(rows) if isinstance(model, Calibrated) else out["chance"]
    return out, log, settings
