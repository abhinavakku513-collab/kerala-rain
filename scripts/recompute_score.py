"""Check headline scores by hand from the saved predictions. Uses none of the project's own code.

    python scripts/recompute_score.py                  (run score_baselines.py first)
    python scripts/recompute_score.py full_logistic    (run check_full_logistic.py first)
"""
import csv
import sys
from collections import defaultdict

import pyarrow.parquet as pq

LIMIT = 64.5
PREFIX = sys.argv[1] if len(sys.argv) > 1 else "baseline"
truth = {(r["target_label"], r["district"]): r["imd_max_mm"] >= LIMIT
         for r in pq.read_table("data/interim/model_table.parquet", columns=["target_label", "state", "district", "imd_max_mm", "year"],
                                filters=[("year", "in", [2006, 2007, 2008, 2009]), ("state", "==", "Kerala")]).to_pylist()}
errors, missed, count = defaultdict(list), defaultdict(int), defaultdict(int)
rows = pq.read_table(f"data/interim/{PREFIX}_predictions.parquet", filters=[("threshold_mm", "==", LIMIT), ("role", "==", "evaluate")]).to_pylist()
with open(f"reports/{PREFIX}_alert_levels.csv", newline="") as f:
    levels = {(r["model"], int(r["evaluate"])): float(r["alert_level"]) for r in csv.DictReader(f) if float(r["threshold_mm"]) == LIMIT}
for r in rows:
    event = truth[r["target_label"], r["district"]]
    errors[r["model"]].append((r["chance"] - event) ** 2)
    if event:
        count[r["model"]] += 1
        missed[r["model"]] += r["chance"] < levels[r["model"], r["evaluate"]] - 5e-7  # levels are saved to 6 decimals

with open(f"reports/{PREFIX}_scores.csv", newline="") as f:
    saved = {r["model"]: r for r in csv.DictReader(f) if float(r["threshold_mm"]) == LIMIT and r["scope"] == "2006-2009" and r["record"] == "IMD"}
usual = sum(errors["climatology"]) / len(errors["climatology"])
good = True
for model, squares in sorted(errors.items()):
    skill, rate = 1 - sum(squares) / len(squares) / usual, missed[model] / count[model]
    match = (abs(skill - float(saved[model]["skill_vs_climatology"])) < 2e-6 and abs(rate - float(saved[model]["miss_rate"])) < 2e-6
             and len(squares) == int(saved[model]["district_days"]) and count[model] == int(saved[model]["events"]))
    good &= match
    print(f"{model:20s} rows {len(squares)}, events {count[model]}, skill over climatology {skill:.6f} (saved {saved[model]['skill_vs_climatology']}), "
          f"miss rate {rate:.6f} (saved {saved[model]['miss_rate']}): {'match' if match else 'DIFFERENT'}")
if not good:
    raise SystemExit("STOP: a score does not match")
