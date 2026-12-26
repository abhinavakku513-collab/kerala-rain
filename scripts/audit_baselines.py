"""Leakage audit of the baselines: items 2-8 and 10-12 of the leakage-audit skill.
Items 1 and 9 are about the table itself: run scripts/audit_table.py for them.

    python scripts/audit_baselines.py      (run score_baselines.py first)
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from audit_table import split_years, verdict
from run_baselines import FITS, PREDICTIONS, run_parts

from kerala_rain.baselines import (
    CLIMATOLOGY,
    CORRECTED,
    CSGD,
    ENSEMBLE,
    LGBM_FEATURES,
    LIGHTGBM,
    MODELS,
    load_development_rows,
)
from kerala_rain.config import SEED
from kerala_rain.metrics import brier_skill
from kerala_rain.model_table import FEATURES, TAGS, TARGETS
from kerala_rain.observations import ROOT
from kerala_rain.split_features import imerg_limits
from kerala_rain.splits import DEV_YEARS, Split, development_splits

OUT = ROOT / "reports" / "baseline_leakage_tests.csv"
MAIN = 64.5
SHUFFLES = 2             # with 3 training years only 2 full shuffles exist
VANISHED = 0.05          # shuffled skill must stay below this; the real models score 0.15 to 0.21
KEY = ["evaluate", "model", "target_label", "district"]


def shuffled(table: pd.DataFrame, split: Split, turn: int) -> pd.DataFrame:
    """Give every training year the targets of another training year. Districts and season days stay in place."""
    rng = np.random.default_rng(SEED)
    found: list[tuple[int, ...]] = []
    while len(found) <= turn:
        order = tuple(int(y) for y in rng.permutation(split.train))
        if all(a != b for a, b in zip(order, split.train, strict=True)) and order not in found:
            found.append(order)
    source = dict(zip(split.train, found[turn], strict=True))
    place = ["year", "district", "season_day"]
    given = table.set_index(place)[list(TARGETS)]
    out, where = table.copy(), table["year"].isin(split.train)
    wanted = out.loc[where, place].assign(year=out.loc[where, "year"].map(source))
    out.loc[where, list(TARGETS)] = given.loc[pd.MultiIndex.from_frame(wanted)].to_numpy()
    return out


def spoiled(table: pd.DataFrame, split: Split) -> pd.DataFrame:
    """Reverse the observed rain of the calibration and evaluated years."""
    out, where = table.copy(), ~table["year"].isin(split.train)
    for c in ("imd_max_mm", "imerg_max_mm"):
        out.loc[where, c] = 500 - out.loc[where, c]
    for limit, tag in TAGS.items():
        out[f"imd_event_{tag}"] = (out["imd_max_mm"] >= limit).astype("int8")
    return out


def skill(made: pd.DataFrame, table: pd.DataFrame, usual: pd.DataFrame) -> pd.Series:
    """Skill over climatology against IMD in the evaluated years, by model."""
    truth = table.set_index(["target_label", "district"])[f"imd_event_{TAGS[MAIN]}"]
    rows = made[made["role"] == "evaluate"].merge(usual[["target_label", "district", "chance"]], on=["target_label", "district"], suffixes=("", "_usual"))
    y = truth.loc[pd.MultiIndex.from_frame(rows[["target_label", "district"]])].to_numpy()
    return rows.assign(y=y).groupby("model")[["chance", "y", "chance_usual"]].apply(lambda g: brier_skill(g["chance"], g["y"], g["chance_usual"]))


def main() -> None:
    table, _ = load_development_rows()
    saved = pd.read_parquet(PREDICTIONS)
    main_rows = saved[saved["threshold_mm"] == MAIN]
    usual = main_rows[(main_rows["model"] == CLIMATOLOGY) & (main_rows["role"] == "evaluate")]
    splits, fitted = development_splits(), (CORRECTED, CSGD, LIGHTGBM)
    checks = []

    fits = pd.read_csv(FITS)
    slopes = fits[fits["calibration_slope"].notna()].groupby(["threshold_mm", "model"])["calibration_slope"].nunique()
    checks.append(verdict(f"2. Calibration is fitted again in each split: distinct slopes per model {sorted(set(slopes))} of 4", (slopes == 4).all()))
    roles = saved.groupby(["evaluate", "role"])["year"].unique().map(lambda v: sorted(int(y) for y in v))
    print(roles.to_string())
    checks.append(split_years(table) and all(roles[s.evaluate, "evaluate"] == [s.evaluate] and roles[s.evaluate, "calibrate"] == list(s.calibrate) for s in splits))

    # Every rerun below goes through the same code as the real results.
    canary = table.assign(canary=table[f"imd_event_{TAGS[MAIN]}"].astype(float))
    first = splits[0]
    jobs = {"spoiled": [(spoiled(table, first), first, m, (MAIN,), ()) for m in MODELS],
            "canary": [(canary, s, m, (MAIN,), ("canary",)) for s in splits for m in (CORRECTED, LIGHTGBM)],
            "removed": [(table, first, m, (MAIN,), ()) for m in (CORRECTED, LIGHTGBM)]}
    jobs |= {f"shuffle {t + 1}": [(shuffled(table, s, t), s, m, (MAIN,), ()) for s in splits for m in fitted] for t in range(SHUFFLES)}
    # One pool for everything, so the slow jobs share the workers. The names are put back afterwards.
    names = [name for name, group in jobs.items() for _ in group]
    parts = run_parts([job for group in jobs.values() for job in group])
    made = {name: pd.concat([p for n, p in zip(names, parts, strict=True) if n == name], ignore_index=True) for name in jobs}

    def same_as_saved(name: str) -> bool:
        both = made[name].merge(main_rows, on=KEY, suffixes=("", "_saved"), validate="one_to_one")
        return len(both) == len(made[name]) and np.allclose(both["chance"], both["chance_saved"], rtol=0, atol=1e-12)

    checks.append(verdict("4. Reversing the rain of the calibration and evaluated years changes no prediction (all 5 models, 2006 split)", same_as_saved("spoiled")))
    code = {p: p.read_text(encoding="utf-8") for folder in ("src", "scripts") for p in (ROOT / folder).rglob("*.py")}
    unlock = [p.name for p, text in code.items() if re.search(r"unlocked\s*=\s*True", text) and p.name not in ("audit_baselines.py", "final_test.py", "final_test_2021_2025.py")]  # the approved places: the final test, and the extra test that rebuilds its 2019 model
    late = [p.name for p in (ROOT / "reports").glob("baseline_*.csv") if "evaluate" in (t := pd.read_csv(p)) and t["evaluate"].max() > 2009]
    print(f"  years in saved predictions: {saved['year'].min()}-{saved['year'].max()}; code that unlocks the test: {unlock}; reports past 2009: {late}")
    checks.append(verdict("5. No model result on 2010-2019", saved["year"].isin(DEV_YEARS).all() and not unlock and not late))
    used = {CORRECTED: ENSEMBLE, CSGD: ENSEMBLE, **{f"{LIGHTGBM}, {k}": v for k, v in LGBM_FEATURES.items()}}
    for name, columns in used.items():
        print(f"  {name}: {', '.join(columns)}")
    known = {c for group in FEATURES.values() for c in group}
    checks.append(verdict("6 and 12. No feature is a target or rain from the predicted day (meanings: docs/DATA_DICTIONARY.md)",
                          all(set(c) <= known and not set(c) & set(TARGETS) for c in used.values())))

    results = pd.DataFrame({"real": skill(main_rows, table, usual)} | {n: skill(made[n], table, usual) for n in made if n.startswith("shuffle")}
                           | {"canary": skill(made["canary"], table, usual)}).loc[list(fitted)]
    results.rename_axis("model").reset_index().to_csv(OUT, index=False, float_format="%.6f")
    print("Brier skill over climatology, 2006-2009, 64.5 mm, IMD:\n" + results.round(4).to_string())
    shuffles = results.filter(like="shuffle")
    checks.append(verdict(f"7. Skill vanishes when training years' targets are shuffled (largest {shuffles.max().max():.3f}, limit {VANISHED})", (shuffles < VANISHED).all().all()))
    checks.append(verdict("8. The canary makes the score jump, and without it the saved predictions come back",
                          (results["canary"].dropna() > 0.9).all() and results["canary"].notna().sum() == 2 and same_as_saved("removed")))
    same = all(imerg_limits(table, s, MAIN).equals(imerg_limits(spoiled(table, s), s, MAIN)) for s in splits)
    checks.append(verdict("10. IMERG limits do not change when later years do", same))
    soft = [p.name for p, text in code.items() if "soft_label" in text and p.name not in ("truth.py", "audit_baselines.py", "borrowing.py", "audit_borrowing.py")]
    checks.append(verdict(f"11. Soft labels are not used in Phase 5. Files that call them, apart from the Phase 6 method: {soft}", not soft))
    if not all(checks):
        raise SystemExit("STOP: a leakage check failed")


if __name__ == "__main__":
    main()
