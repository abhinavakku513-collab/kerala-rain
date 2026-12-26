"""Fit the five baselines on every development split and save their predictions (2006-2009).

    python scripts/run_baselines.py      (needs build_table.py first; then run score_baselines.py)

Training uses the split's training years only. Nothing here reads 2010-2019.
"""
from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from kerala_rain.baselines import (
    CSGD,
    LIGHTGBM,
    MODELS,
    load_development_rows,
    run_split,
)
from kerala_rain.config import THRESHOLDS_MM
from kerala_rain.observations import ROOT
from kerala_rain.splits import Split, development_splits

LIMITS = THRESHOLDS_MM[:2]  # 204.5 mm is counts only
PREDICTIONS = ROOT / "data" / "interim" / "baseline_predictions.parquet"
FITS = ROOT / "reports" / "baseline_fits.csv"
SETTINGS = ROOT / "reports" / "baseline_lightgbm_settings.csv"
WORKERS = 8  # half the logical cores here

Job = tuple[pd.DataFrame, Split, str, Sequence[float], Sequence[str]]


def one_job(job: Job) -> list[tuple[pd.DataFrame, dict, pd.DataFrame]]:
    table, split, name, limits, extra = job
    return [run_split(table, split, limit, name, extra) for limit in limits]


def run_all(jobs: list[Job]) -> list[list[tuple[pd.DataFrame, dict, pd.DataFrame]]]:
    """Results in the order given. Slow jobs start first so that none is left waiting at the end."""
    order = sorted(range(len(jobs)), key=lambda i: (jobs[i][2] != LIGHTGBM, jobs[i][2] != CSGD, -jobs[i][1].evaluate))
    with ProcessPoolExecutor(WORKERS) as pool:
        running = {i: pool.submit(one_job, jobs[i]) for i in order}
        return [running[i].result() for i in range(len(jobs))]


def run_parts(jobs: list[Job]) -> list[pd.DataFrame]:
    """Predictions only, one table per job."""
    return [pd.concat([made for made, _, _ in parts], ignore_index=True) for parts in run_all(jobs)]


def run_jobs(jobs: list[Job]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(predictions, fit log, setting scores)."""
    predictions, logs, settings = zip(*(part for parts in run_all(jobs) for part in parts), strict=True)
    keys = ["threshold_mm", "model", "evaluate"]
    return (pd.concat(predictions, ignore_index=True), pd.DataFrame(logs).sort_values(keys, ignore_index=True),
            pd.concat(settings, ignore_index=True))


def main() -> None:
    table, dropped = load_development_rows()
    print(f"Kerala rows 2000-2009: {len(table)}. Dropped for every model, no previous-day forecast: {len(dropped)}, "
          f"rain days {sorted(set(dropped['target_label'].dt.strftime('%Y-%m-%d')))}")
    predictions, fits, settings = run_jobs([(table, s, m, LIMITS, ()) for s in development_splits() for m in MODELS])
    sizes = predictions.groupby(["threshold_mm", "evaluate", "role", "model"]).size().unstack()
    if sizes.isna().any().any() or (sizes.nunique(axis=1) != 1).any():
        raise SystemExit("STOP: the models did not run on the same rows")
    predictions.to_parquet(PREDICTIONS, index=False)
    fits.to_csv(FITS, index=False, float_format="%.4f")
    settings[settings["model"] == LIGHTGBM].to_csv(SETTINGS, index=False, float_format="%.6f")
    print(fits.drop(columns="train_years").round(3).to_string(index=False))
    print(f"Fallbacks to climatology: {(fits['fallback'] != '').sum()} of {len(fits)}")


if __name__ == "__main__":
    main()
