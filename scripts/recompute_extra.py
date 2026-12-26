"""Check the numbers the moisture and wind decision rests on. Uses none of the project's own code.

    python scripts/recompute_extra.py      (run run_extra.py first)
"""
import csv

import numpy as np
import pyarrow.parquet as pq

LIMIT, PAIR = 64.5, ("with moisture and wind", "neither")
truth = {(r["target_label"], r["district"]): float(r["imd_max_mm"] >= LIMIT) for r in pq.read_table(
    "data/interim/model_table.parquet", columns=["target_label", "state", "district", "imd_max_mm", "year"],
    filters=[("year", "in", [2006, 2007, 2008, 2009]), ("state", "==", "Kerala")]).to_pylist()}
chance = {name: {} for name in PAIR}
for r in pq.read_table("data/interim/extra_predictions.parquet", filters=[("threshold_mm", "==", LIMIT), ("role", "==", "evaluate"), ("model", "in", list(PAIR))]).to_pylist():
    chance[r["model"]][r["target_label"], r["district"]] = r["chance"]
if chance[PAIR[0]].keys() != chance[PAIR[1]].keys():
    raise SystemExit("STOP: the two models cover different rows")
gain, size = {}, {}
for key in chance[PAIR[0]]:
    week = tuple(key[0].isocalendar())[:2]
    a, b = ((chance[name][key] - truth[key]) ** 2 for name in PAIR)
    gain[week] = gain.get(week, 0.0) + a - b
    size[week] = size.get(week, 0) + 1
weeks = sorted(gain)
g, n = np.array([gain[w] for w in weeks]), np.array([size[w] for w in weeks])
draws = np.random.default_rng(42).multinomial(len(weeks), np.full(len(weeks), 1 / len(weeks)), size=2000)
low, high = np.percentile(draws @ g / (draws @ n), [2.5, 97.5])
with open("reports/extra_decision.csv", newline="") as f:
    saved = next(r for r in csv.DictReader(f) if r["record"] == "IMD")
mine = {"brier_a_minus_b": g.sum() / n.sum(), "brier_low": low, "brier_high": high}
print(f"{n.sum()} district-days, {int(sum(truth[k] for k in chance[PAIR[0]]))} events, {len(weeks)} weeks")
for name, value in mine.items():
    print(f"{name}: {value:.7f} (saved {saved[name]})")
if any(abs(v - float(saved[k])) > 1e-6 for k, v in mine.items()):
    raise SystemExit("STOP: a number does not match")
print("match")
