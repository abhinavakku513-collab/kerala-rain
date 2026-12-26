"""Added after seeing the Phase 5 results: is LightGBM's lead from the model or from its extra inputs?

    python scripts/check_full_logistic.py      (run run_baselines.py and score_baselines.py first)

Fits logistic regression with LightGBM's inputs on the 2006-2009 splits, then scores it beside the
saved climatology, corrected forecast and LightGBM predictions. The Phase 5 files are not changed.
corrected -> full logistic changes only the inputs; full logistic -> LightGBM changes only the model.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from audit_baselines import SHUFFLES, VANISHED, shuffled, skill, spoiled
from audit_table import verdict
from run_baselines import LIMITS, PREDICTIONS, WORKERS, run_all
from score_baselines import (
    NOTE,
    REPORTS,
    SCOPES,
    draw_curves,
    draw_reliability,
    reliability_table,
    show,
    value_table,
)

from kerala_rain.baselines import (
    CLIMATOLOGY,
    CORRECTED,
    FULL_LOGISTIC,
    LIGHTGBM,
    load_development_rows,
)
from kerala_rain.model_table import TAGS
from kerala_rain.observations import ROOT
from kerala_rain.scoring import add_alerts, add_events, misses_by_agreement, score_all
from kerala_rain.splits import DEV_YEARS, development_splits

COMPARED = (CLIMATOLOGY, CORRECTED, FULL_LOGISTIC, LIGHTGBM)
PREFIX = "full_logistic"
OUT = ROOT / "data" / "interim" / f"{PREFIX}_predictions.parquet"
MAIN = LIMITS[0]
KEY = ["target_label", "district", "evaluate"]


def fit_all(table: pd.DataFrame) -> dict[str, list]:
    """Real fits and the leakage reruns, all in one pool."""
    splits = development_splits()
    canary = table.assign(canary=table[f"imd_event_{TAGS[MAIN]}"].astype(float))
    jobs = {"real": [(table, s, FULL_LOGISTIC, LIMITS, ()) for s in splits],
            "spoiled": [(spoiled(table, s), s, FULL_LOGISTIC, (MAIN,), ()) for s in splits],
            "canary": [(canary, s, FULL_LOGISTIC, (MAIN,), ("canary",)) for s in splits],
            **{f"shuffle {t + 1}": [(shuffled(table, s, t), s, FULL_LOGISTIC, (MAIN,), ()) for s in splits] for t in range(SHUFFLES)}}
    names = [name for name, group in jobs.items() for _ in group]
    done = run_all([job for group in jobs.values() for job in group])
    return {name: [part for n, parts in zip(names, done, strict=True) if n == name for part in parts] for name in jobs}


def audit(made: dict[str, pd.DataFrame], table: pd.DataFrame, saved: pd.DataFrame) -> list[bool]:
    usual = saved[(saved["model"] == CLIMATOLOGY) & (saved["role"] == "evaluate") & (saved["threshold_mm"] == MAIN)]
    real = made["real"][made["real"]["threshold_mm"] == MAIN]
    skills = {name: skill(real if name == "real" else part, table, usual)[FULL_LOGISTIC] for name, part in made.items() if name != "spoiled"}
    pd.DataFrame([{"model": FULL_LOGISTIC, **skills}]).to_csv(REPORTS / f"{PREFIX}_leakage_tests.csv", index=False, float_format="%.6f")
    both = real.merge(made["spoiled"], on=KEY, suffixes=("", "_spoiled"), validate="one_to_one")
    print("Brier skill over climatology, 64.5 mm, IMD:", {k: round(v, 4) for k, v in skills.items()})
    return [verdict("4. Reversing later years' rain changes no prediction (4 splits)", len(both) == len(real) and np.allclose(both["chance"], both["chance_spoiled"], rtol=0, atol=1e-12)),
            verdict("5. No result past 2009", bool(made["real"]["year"].isin(DEV_YEARS).all())),
            verdict(f"7. Shuffled skill below {VANISHED}", max(v for k, v in skills.items() if k.startswith("shuffle")) < VANISHED),
            verdict("8. Canary makes the score jump", skills["canary"] > 0.9)]


def score_one(job: tuple[pd.DataFrame, int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One period. The periods do not depend on each other, so they run side by side."""
    rows, number = job
    return score_all(rows, [SCOPES[number]], (CLIMATOLOGY, CORRECTED))


def main() -> None:
    table, _ = load_development_rows()
    saved = pd.read_parquet(PREDICTIONS)
    parts = fit_all(table)
    made = {name: pd.concat([p for p, _, _ in group], ignore_index=True) for name, group in parts.items()}
    if not all(audit(made, table, saved)):
        raise SystemExit("STOP: a leakage check failed")
    predictions = pd.concat([saved[saved["model"].isin(COMPARED)], made["real"]], ignore_index=True)
    predictions.to_parquet(OUT, index=False)
    fits = pd.DataFrame([log for _, log, _ in parts["real"]]).sort_values(["threshold_mm", "evaluate"])
    settings = pd.concat([s for _, _, s in parts["real"]], ignore_index=True)

    rows, levels = add_alerts(add_events(predictions, table, development_splits()))
    rows = rows[rows["role"] == "evaluate"].reset_index(drop=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        scores, pairs = (pd.concat(t, ignore_index=True) for t in zip(*pool.map(score_one, [(rows, i) for i in range(len(SCOPES))]), strict=True))
    bins, values, agreed = reliability_table(rows, COMPARED), value_table(rows, COMPARED), misses_by_agreement(rows)
    for name, data in {"scores": scores, "differences": pairs, "alert_levels": levels, "fits": fits, "settings": settings, "reliability": bins,
                       "relative_value": values, "misses_by_agreement": agreed}.items():
        data.assign(evidence=data["threshold_mm"].map(NOTE)).to_csv(REPORTS / f"{PREFIX}_{name}.csv", index=False, float_format="%.6f")
    for limit in NOTE:
        draw_reliability(bins, limit, COMPARED, PREFIX)
        draw_curves(rows, values, limit, COMPARED, PREFIX)
    print(fits[["evaluate", "threshold_mm", "train_events", "train_episodes", "setting", "calibration_slope", "fallback"]].to_string(index=False))
    show(scores, pairs)
    print("\n" + agreed.pivot(index=["threshold_mm", "event_seen_by", "events", "episodes"], columns="model", values="miss_rate").round(4).to_string())


if __name__ == "__main__":
    main()
