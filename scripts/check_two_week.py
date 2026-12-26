"""The baseline and borrowing comparisons again with 1-week and 2-week blocks side by side: does any conclusion change? Fits nothing.

    python scripts/check_two_week.py      (needs the saved predictions of both)

If a verdict changes, the wider of the two intervals decides.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import product

import pandas as pd
from check_full_logistic import OUT as LOGISTIC
from run_baselines import PREDICTIONS as BASELINES
from run_baselines import WORKERS
from run_borrowing import PREDICTIONS as BORROWING
from run_extra import OUT as EXTRA
from run_extra import WITH_EXTRA
from score_baselines import NOTE, REPORTS, SCOPES
from score_borrowing import against

from kerala_rain.alert_rules import BLOCK_WEEKS
from kerala_rain.baselines import (
    CLIMATOLOGY,
    CORRECTED,
    FULL_LOGISTIC,
    LIGHTGBM,
    load_development_rows,
)
from kerala_rain.borrowing import NEITHER
from kerala_rain.scoring import Scope, add_events, score_all, verdict
from kerala_rain.splits import development_splits

SHOWN: list[Scope] = [SCOPES[0], SCOPES[-1]]  # all four years, and without 2007
KEYS = ["comparison", "threshold_mm", "scope", "record", "model_a", "model_b"]


def one_job(job: tuple[str, pd.DataFrame, str, int, int]) -> pd.DataFrame:
    group, rows, reference, scope, weeks = job
    return against(score_all(rows, [SHOWN[scope]], (CLIMATOLOGY, CORRECTED), weeks)[1], reference).assign(comparison=group, block_weeks=weeks)


def side_by_side(pairs: pd.DataFrame) -> pd.DataFrame:
    """One line per comparison, with both intervals and the verdict of the wider one."""
    one, two = (pairs[pairs["block_weeks"] == w].drop(columns="block_weeks") for w in BLOCK_WEEKS)
    out = one.merge(two.drop(columns=["brier_a_minus_b", "ap_a_minus_b"]), on=KEYS, suffixes=("_1w", "_2w"), validate="one_to_one")
    for name in ("brier", "ap"):
        size = {w: out[f"{name}_high_{w}w"] - out[f"{name}_low_{w}w"] for w in BLOCK_WEEKS}
        low, high = (out[f"{name}_{end}_2w"].where(size[2] >= size[1], out[f"{name}_{end}_1w"]) for end in ("low", "high"))
        out[f"{name}_verdict_wider"] = [verdict(a, b) for a, b in zip(low, high, strict=True)]
        out[f"{name}_changes"] = out[f"{name}_verdict_1w"] != out[f"{name}_verdict_wider"]
    return out


def main() -> None:
    table, _ = load_development_rows()
    base, extra, logistic = (pd.read_parquet(p) for p in (BASELINES, EXTRA, LOGISTIC))
    plain = base[base["model"].isin([CLIMATOLOGY, CORRECTED])]
    groups = {"baselines": (base, LIGHTGBM), "borrowing": (pd.concat([pd.read_parquet(BORROWING).query("kind == @LIGHTGBM"), plain]), NEITHER),
              "full logistic": (pd.concat([logistic[logistic["model"] == FULL_LOGISTIC], base]), LIGHTGBM),
              "moisture and wind": (extra[extra["model"].isin([NEITHER, WITH_EXTRA, CLIMATOLOGY, CORRECTED])], NEITHER)}
    jobs = []
    for group, (made, reference) in groups.items():
        rows = add_events(made[made["role"] == "evaluate"].reset_index(drop=True), table, development_splits()).assign(alert=False)
        jobs += [(group, rows[rows["threshold_mm"] == mm], reference, scope, weeks) for mm, scope, weeks in product(NOTE, range(len(SHOWN)), BLOCK_WEEKS)]
    with ProcessPoolExecutor(WORKERS) as pool:
        both = side_by_side(pd.concat(pool.map(one_job, jobs), ignore_index=True))
    both = both.drop_duplicates(KEYS[1:]).reset_index(drop=True)
    both.assign(evidence=both["threshold_mm"].map(NOTE)).to_csv(REPORTS / "two_week_check.csv", index=False, float_format="%.6f")
    pd.set_option("display.width", 260)
    show = [*KEYS, "brier_a_minus_b", "brier_low_1w", "brier_high_1w", "brier_low_2w", "brier_high_2w", "brier_verdict_wider"]
    main_rows = both[(both["threshold_mm"] == 64.5) & (both["scope"] == SHOWN[0][0]) & both["record"].isin(["IMD", "IMERG"])]
    print(main_rows[show].round(5).to_string(index=False))
    print(f"\nBrier verdicts that change, of {len(both)}\n" + both[both["brier_changes"]][show].round(5).to_string(index=False))
    print(f"\nAverage precision verdicts that change: {both['ap_changes'].sum()}\n" + both[both["ap_changes"]][[*KEYS, "ap_a_minus_b", "ap_verdict_1w", "ap_verdict_wider"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
