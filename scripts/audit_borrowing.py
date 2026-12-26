"""Leakage audit of soft labels and borrowing, on the 2006-2009 splits at 64.5 mm.

    python scripts/audit_borrowing.py            leakage checks (run score_borrowing.py first)
    python scripts/audit_borrowing.py --550      confirm the runs with and without the 550 mm value are identical
"""
from __future__ import annotations

import re
import sys

import numpy as np
import pandas as pd
from audit_baselines import SHUFFLES, VANISHED, shuffled, skill, spoiled
from audit_table import verdict
from run_baselines import LIMITS
from run_baselines import PREDICTIONS as BASELINES
from run_borrowing import FITS, KEY, PREDICTIONS, REPORTS, join, make_jobs, run_jobs

from kerala_rain.baselines import CLIMATOLOGY, load_development_rows
from kerala_rain.borrowing import (
    EQUAL,
    NEITHER,
    VERSIONS,
    training_labels,
    training_weights,
)
from kerala_rain.model_table import TAGS
from kerala_rain.observations import ROOT
from kerala_rain.splits import DEV_YEARS, development_splits

MAIN = LIMITS[0]
WORKERS = 6              # leaves room for other work
TESTED = [v for v in VERSIONS if v.name in (NEITHER, "B tau 1", "A+B trust 0.5 tau 1", EQUAL)]
ALL_KEYS = ["kind", "model", *KEY]
DOUBTFUL = ("Uttara Kannada", pd.Timestamp("2007-08-11"))
LATER_DAYS = 9           # the 7-day observed rain still contains that day 9 labels later


def largest_gap(made: pd.DataFrame, saved: pd.DataFrame) -> float:
    both = made.merge(saved, on=ALL_KEYS, suffixes=("", "_saved"), validate="one_to_one")
    if len(both) != len(made):
        raise SystemExit("STOP: the two runs do not cover the same rows")
    return float(np.abs(both["chance"] - both["chance_before_order"]).max())


def without_550(table: pd.DataFrame) -> pd.DataFrame:
    """The table without the doubtful value and the helper rows whose observed-rain inputs contain it."""
    district, day = DOUBTFUL
    return table[~((table["district"] == district) & table["target_label"].between(day, day + pd.Timedelta(days=LATER_DAYS)))].reset_index(drop=True)


def confirm_550(table: pd.DataFrame, saved: pd.DataFrame) -> bool:
    """Take the value out, with the helper rows whose observed-rain inputs contain it, and fit again."""
    kept = without_550(table)
    value = table.loc[(table["district"] == DOUBTFUL[0]) & (table["target_label"] == DOUBTFUL[1]), "imd_max_mm"].item()
    borrowing = [v for v in VERSIONS if v.tau is not None]
    made, _ = join(run_jobs(make_jobs(kept, development_splits(), versions=borrowing), WORKERS))
    gap = largest_gap(made, saved)
    pd.DataFrame([{"value_mm": value, "rows_removed": len(table) - len(kept), "predictions_compared": len(made), "largest_difference": gap,
                   "last_training_year": max(y for s in development_splits() for y in s.train)}]).to_csv(REPORTS / "borrowing_550_check.csv", index=False)
    print(f"Removed {len(table) - len(kept)} rows, largest value {value:.1f} mm; {len(made)} predictions compared, largest difference {gap}")
    return verdict("With and without the 550 mm value: identical. No split trains on 2007, so this does NOT show the value is harmless", gap == 0)


def leakage(table: pd.DataFrame, saved: pd.DataFrame) -> list[bool]:
    splits = development_splits()
    canary = table.assign(canary=table[f"imd_event_{TAGS[MAIN]}"].astype(float))
    ends = (splits[0], splits[-1])
    groups = {"spoiled": [j for s in ends for j in make_jobs(spoiled(table, s), [s], (MAIN,), TESTED)],
              "canary": make_jobs(canary, splits, (MAIN,), TESTED, ("canary",)),
              **{f"shuffle {t + 1}": [j for s in splits for j in make_jobs(shuffled(table, s, t), [s], (MAIN,), TESTED)] for t in range(SHUFFLES)}}
    names = [n for n, jobs in groups.items() for _ in jobs]
    done = run_jobs([j for jobs in groups.values() for j in jobs], WORKERS)
    made = {n: join([p for m, p in zip(names, done, strict=True) if m == n])[0] for n in groups}

    base = pd.read_parquet(BASELINES)
    usual = base[(base["model"] == CLIMATOLOGY) & (base["role"] == "evaluate") & (base["threshold_mm"] == MAIN)]
    parts = {"real": saved[(saved["threshold_mm"] == MAIN) & saved["model"].isin([v.name for v in TESTED])], **{n: m for n, m in made.items() if n != "spoiled"}}
    skills = pd.concat({kind: pd.DataFrame({n: skill(p[p["kind"] == kind], table, usual) for n, p in parts.items()}) for kind in saved["kind"].unique()}, names=["kind", "model"])
    skills.reset_index().to_csv(REPORTS / "borrowing_leakage_tests.csv", index=False, float_format="%.6f")
    print("Brier skill over climatology, 64.5 mm, IMD\n" + skills.round(4).to_string())
    weights = [training_weights(table, s, 1.0) for s in splits]
    firsts = [w[: len(weights[0])] for w in weights]
    late = [training_weights(spoiled(table, s), s, 1.0) for s in splits]
    labels = all(np.array_equal(training_labels(table, s, MAIN, 0.5)[0], training_labels(spoiled(table, s), s, MAIN, 0.5)[0]) for s in splits)
    code = {p: p.read_text(encoding="utf-8") for folder in ("src", "scripts") for p in (ROOT / folder).rglob("*.py")}
    users = sorted(p.name for p, text in code.items() if re.search(r"soft_label|training_labels", text))
    allowed = {"truth.py", "borrowing.py", "audit_borrowing.py", "audit_baselines.py"}
    print(f"  files that mention soft labels: {users}")
    scoring = " ".join(text for p, text in code.items() if p.name in ("scoring.py", "metrics.py", "alerts.py", "score_borrowing.py", "score_baselines.py"))
    unlock = [p.name for p, text in code.items() if re.search(r"unlocked\s*=\s*True", text) and not p.name.startswith("audit_") and p.name not in ("final_test.py", "final_test_2021_2025.py")]
    fits = pd.read_csv(FITS)
    return [
        verdict("2. Similarity weights are worked out again in each split and differ", all(not np.array_equal(a, firsts[0]) for a in firsts[1:])),
        verdict("4 and 10. Reversing later years' rain changes no weight, no label and no prediction (2006 and 2009 splits)",
                all(np.array_equal(a, b) for a, b in zip(weights, late, strict=True)) and labels and largest_gap(made["spoiled"], saved) < 1e-12),
        verdict("5. No model result on 2010-2019", saved["year"].isin(DEV_YEARS).all() and fits["evaluate"].max() <= 2009 and not unlock),
        verdict(f"7. Skill vanishes with shuffled training years (largest {skills.filter(like='shuffle').max().max():.3f}, limit {VANISHED})", (skills.filter(like="shuffle") < VANISHED).all().all()),
        verdict(f"8. The canary makes the score jump (smallest {skills['canary'].min():.3f})", (skills["canary"] > 0.9).all()),
        verdict("11. Soft labels appear in training code only", set(users) <= allowed and not re.search(r"soft_label\(|training_labels|trust\s*=", scoring)),
    ]


def main() -> None:
    table, _ = load_development_rows(helpers=True)
    saved = pd.read_parquet(PREDICTIONS)
    checks = [confirm_550(table, saved)] if "--550" in sys.argv else leakage(table, saved)
    if not all(checks):
        raise SystemExit("STOP: a check failed")


if __name__ == "__main__":
    main()
