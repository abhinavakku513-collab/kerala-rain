"""Check the 2-week decision on the moisture and wind features, and how much it leans on the random seed. No project code.

    python scripts/recompute_two_week.py      (run recheck_extra.py first)
"""
import csv
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq

LIMIT, NEW, OLD, SEEDS = 64.5, "with moisture and wind", "neither", 200
truth = {(r["target_label"], r["district"]): float(r["imd_max_mm"] >= LIMIT) for r in pq.read_table(
    "data/interim/model_table.parquet", columns=["target_label", "state", "district", "imd_max_mm", "year"],
    filters=[("year", "in", [2006, 2007, 2008, 2009]), ("state", "==", "Kerala")]).to_pylist()}
chance = {NEW: {}, OLD: {}}
for r in pq.read_table("data/interim/extra_predictions.parquet", filters=[("threshold_mm", "==", LIMIT), ("role", "==", "evaluate"), ("model", "in", [NEW, OLD])]).to_pylist():
    chance[r["model"]][r["target_label"], r["district"]] = r["chance"]
first = {}
for day, _ in chance[NEW]:
    year, week, _ = day.isocalendar()
    first[year] = min(week, first.get(year, 99))
change, size = defaultdict(float), defaultdict(int)
for key, p in chance[NEW].items():
    year, week, _ = key[0].isocalendar()
    block = year, (week - first[year]) // 2
    change[block] += (p - truth[key]) ** 2 - (chance[OLD][key] - truth[key]) ** 2
    size[block] += 1
blocks = sorted(change)
c, n = np.array([change[b] for b in blocks]), np.array([size[b] for b in blocks])


def ends(seed: int, repeats: int = 2000) -> np.ndarray:
    draws = np.random.default_rng(seed).multinomial(len(blocks), np.full(len(blocks), 1 / len(blocks)), size=repeats)
    return np.percentile(draws @ c / (draws @ n), [2.5, 97.5])


with open("reports/extra_two_week_check.csv", newline="") as f:
    saved = next(r for r in csv.DictReader(f) if r["decides"] == "True")
low, high = ends(42)
print(f"{len(blocks)} blocks, change {c.sum() / n.sum():.7f} [{low:.7f}, {high:.7f}]; saved {saved['brier_change']} [{saved['low']}, {saved['high']}]")
if max(abs(low - float(saved["low"])), abs(high - float(saved["high"])), abs(c.sum() / n.sum() - float(saved["brier_change"]))) > 1e-6:
    raise SystemExit("STOP: a number does not match")
passes = sum(ends(seed)[1] < 0 for seed in range(SEEDS))
print(f"match. With 2,000 repeats, {passes} of {SEEDS} other seeds would also pass. With 1,000,000 repeats the upper end is {ends(42, 1_000_000)[1]:.7f}")
with open("reports/extra_two_week_seeds.csv", "w", newline="") as f:
    csv.writer(f).writerows([["seeds_tried", "seeds_that_pass", "upper_end_1000000_repeats"], [SEEDS, passes, f"{ends(42, 1_000_000)[1]:.7f}"]])
