"""Fit every version of soft labels and borrowing on the 2006-2009 splits and save the predictions.

    python scripts/run_borrowing.py      (run run_baselines.py and check_full_logistic.py first)

Each split uses the setting already chosen for Kerala alone. Nothing here reads 2010-2019.
"""
from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from run_baselines import LIMITS, WORKERS

from kerala_rain.baselines import FULL_LOGISTIC, LIGHTGBM, load_development_rows
from kerala_rain.borrowing import (
    KINDS,
    NEITHER,
    VERSIONS,
    Version,
    put_in_order,
    run_trust,
)
from kerala_rain.observations import ROOT
from kerala_rain.splits import Split, development_splits

REPORTS, INTERIM = ROOT / "reports", ROOT / "data" / "interim"
PREDICTIONS = INTERIM / "borrowing_predictions.parquet"
FITS = REPORTS / "borrowing_fits.csv"
PHASE5 = INTERIM / "full_logistic_predictions.parquet"  # holds LightGBM and the full logistic
KEY = ["threshold_mm", "evaluate", "target_label", "district"]
SAME = 1e-9

Job = tuple[pd.DataFrame, Split, float, str, str, Sequence[Version], Sequence[str]]


def one_job(job: Job) -> tuple[pd.DataFrame, pd.DataFrame]:
    table, split, limit, kind, setting, versions, extra = job
    return run_trust(table, split, limit, kind, setting, versions, extra)


def phase5_settings() -> dict[tuple[str, int, float], str]:
    files = {LIGHTGBM: "baseline_fits.csv", FULL_LOGISTIC: "full_logistic_fits.csv"}
    logs = {kind: pd.read_csv(REPORTS / name).query("model == @kind") for kind, name in files.items()}
    return {(kind, r.evaluate, r.threshold_mm): r.setting for kind, log in logs.items() for r in log.itertuples()}


def make_jobs(table: pd.DataFrame, splits: Sequence[Split], limits: Sequence[float] = LIMITS, versions: Sequence[Version] = VERSIONS,
              extra: Sequence[str] = ()) -> list[Job]:
    """One job per split, limit, model type and trust. The slow ones come first."""
    settings, trusts = phase5_settings(), sorted({v.trust for v in versions})
    return [(table, s, limit, kind, settings[kind, s.evaluate, limit], [v for v in versions if v.trust == t], extra)
            for kind in reversed(KINDS) for s in sorted(splits, key=lambda s: -s.evaluate) for limit in limits for t in trusts]


def run_jobs(jobs: Sequence[Job], workers: int = WORKERS) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(one_job, jobs))


def join(parts: Sequence[tuple[pd.DataFrame, pd.DataFrame]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    made, logs = (pd.concat(p, ignore_index=True) for p in zip(*parts, strict=True))
    return made, logs.sort_values(["threshold_mm", "kind", "model", "evaluate"], ignore_index=True)


def main() -> None:
    table, dropped = load_development_rows(helpers=True)
    print(f"Rows 2000-2009, 33 districts: {len(table)}; dropped, no previous-day forecast: {len(dropped)}")
    made, fits = join(run_jobs(make_jobs(table, development_splits())))
    made = put_in_order(made)
    old = pd.read_parquet(PHASE5).rename(columns={"model": "kind"})
    both = made[made["model"] == NEITHER].merge(old, on=["kind", *KEY], suffixes=("", "_phase5"), validate="one_to_one")
    gap = np.abs(both["chance_before_order"] - both["chance_phase5"]).max()
    print(f"'neither' against Phase 5: {len(both)} predictions, largest difference {gap:.1e}")
    if len(both) != (made["model"] == NEITHER).sum() or gap > SAME:
        raise SystemExit("STOP: 'neither' does not give the Phase 5 predictions again")
    made.to_parquet(PREDICTIONS, index=False)
    fits.to_csv(FITS, index=False, float_format="%.6f")
    moved = made[made["chance"] < made["chance_before_order"]]
    print(f"115.6 mm chances lowered to keep the order: {len(moved)} of {(made['threshold_mm'] == LIMITS[1]).sum()}")
    asked = fits[fits["model"].str.contains("tau")]
    print("Pretest, splits that borrowed (of 4):")
    print(asked.pivot_table(index=["threshold_mm", "kind"], columns="model", values="borrowed", aggfunc="sum").to_string())
    print("IMD label alone, no fair IMERG limit:", fits[fits["imd_label_only"] != ""].groupby(["evaluate", "threshold_mm"])["imd_label_only"].max().to_dict())


if __name__ == "__main__":
    main()
