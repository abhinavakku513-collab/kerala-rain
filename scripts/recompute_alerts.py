"""Work out one split's alert level and scores by hand, and the headline totals. Uses none of the project's own code.

    python scripts/recompute_alerts.py      (run choose_alerts.py first)
"""
import csv
from collections import defaultdict
from datetime import timedelta

import pyarrow.parquet as pq

LIMIT, MODEL, SHOW = 64.5, "with moisture and wind", 2008
rain = {(r["target_label"], r["district"]): (r["imd_max_mm"], r["imerg_max_mm"]) for r in pq.read_table(
    "data/interim/model_table.parquet", columns=["target_label", "state", "district", "imd_max_mm", "imerg_max_mm", "fc2_mean_mm", "fc3_mean_mm", "year"],
    filters=[("year", "<=", 2009), ("state", "==", "Kerala")]).to_pylist() if r["fc3_mean_mm"] is not None and r["fc3_mean_mm"] == r["fc3_mean_mm"]}
rows = pq.read_table("data/interim/extra_predictions.parquet", filters=[("threshold_mm", "==", LIMIT), ("model", "==", MODEL)]).to_pylist()


def by_episode(days):
    """Episode number of each event day: a new one starts after a gap of more than 2 days."""
    out, last, k = {}, None, -1
    for day in sorted(set(days)):
        k += last is None or day - last > timedelta(days=2)
        out[day], last = k, day
    return out


def losses(events, level):
    """Share of each episode's events without an alert."""
    number, missed, size = by_episode(d for d, _ in events), defaultdict(int), defaultdict(int)
    for day, chance in events:
        size[number[day]] += 1
        missed[number[day]] += chance < level
    return [missed[k] / size[k] for k in size]


def level_for(events, target):
    best = None
    for level in sorted({c for _, c in events}):
        lost = losses(events, level)
        if (sum(lost) + 1) / (len(lost) + 1) > target + 1e-12:
            break
        best = level
    return best


with open("reports/alert_levels.csv", newline="") as f:
    saved_levels = {(int(r["evaluate"]), round(float(r["target"]), 2)): float(r["alert_level"]) for r in csv.DictReader(f)
                    if r["model"] == MODEL and r["weights"] == "equal" and float(r["threshold_mm"]) == LIMIT}
with open("reports/alert_scores.csv", newline="") as f:
    saved = {(r["scope"], r["record"], r["rule"]): r for r in csv.DictReader(f) if float(r["threshold_mm"]) == LIMIT}
good = True


def check(name, mine, theirs):
    global good
    match = abs(mine - float(theirs)) < 1e-6
    good &= match
    print(f"  {name}: {mine:.6f} (saved {theirs}) {'match' if match else 'DIFFERENT'}")


for target in (0.1, 0.2):
    pooled = defaultdict(list)
    for year in (2006, 2007, 2008, 2009):
        old = [(r["target_label"], r["chance"]) for r in rows if r["evaluate"] == year and r["role"] == "calibrate" and rain[r["target_label"], r["district"]][0] >= LIMIT]
        level = level_for(old, target)
        limits = {}
        for district in {d for _, d in rain}:
            train = [v for (day, d), v in rain.items() if d == district and day.year < year - 3]
            limits[district] = sorted(b for _, b in train)[-sum(a >= LIMIT for a, _ in train)]  # as many IMERG events as IMD events
        for r in rows:
            if r["evaluate"] == year and r["role"] == "evaluate":
                imd, imerg = rain[r["target_label"], r["district"]]
                for name, event in (("IMD", imd >= LIMIT), ("IMERG", imerg >= limits[r["district"]])):
                    pooled[name].append((r["target_label"], r["chance"] >= level, event))
        if year == SHOW:
            lost = losses(old, level)
            print(f"\n{year}, target {target:.0%}: {len(old)} IMD events in {len(lost)} episodes of {year - 3}-{year - 1}.")
            print(f"  At level {level:.6f} the shares missed add up to {sum(lost):.4f}. ({sum(lost):.4f} + 1) / ({len(lost)} + 1) = {(sum(lost) + 1) / (len(lost) + 1):.4f}, within {target}.")
            higher = min(c for _, c in old if c > level)
            worse = losses(old, higher)
            print(f"  At the next level, {higher:.6f}, it is {(sum(worse) + 1) / (len(worse) + 1):.4f}, too high.")
        check(f"alert level {year}, {target:.0%}", level, saved_levels[year, target])
    for scope in (str(SHOW), "2006-2009"):
        for name, all_days in pooled.items():
            days = [d for d in all_days if scope == "2006-2009" or d[0].year == SHOW]
            theirs = saved[scope, name, f"{MODEL}, equal, {target:.0%} target"]
            hit, miss, false = (sum(a == x and e == z for _, a, e in days) for x, z in ((True, True), (False, True), (True, False)))
            lost = losses([(d, float(a)) for d, a, e in days if e], 0.5)
            print(f" {scope}, {name}: {len(days)} district-days, {hit + miss} events, {len(lost)} episodes, {hit} hits, {miss} misses, {false} false alarms")
            check("miss rate per episode", sum(lost) / len(lost), theirs["miss_rate_by_episode"])
            check("plain miss rate", miss / (hit + miss), theirs["miss_rate"])
            check("false alarm ratio", false / (hit + false), theirs["false_alarm_ratio"])
            check("CSI", hit / (hit + miss + false), theirs["csi"])
            check("events", hit + miss, theirs["events"])
            check("episodes", len(lost), theirs["episodes"])
if not good:
    raise SystemExit("STOP: a number does not match")
print("\nall match")
