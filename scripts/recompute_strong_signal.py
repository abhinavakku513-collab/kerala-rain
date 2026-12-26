"""Work out the Strong signal levels, headline scores and choice again. Uses none of the project's own code.

    python scripts/recompute_strong_signal.py      (run choose_strong_signal.py first)

The intervals are not repeated here; the saved ones are read when the rule needs them.
"""
import csv
from collections import defaultdict
from datetime import timedelta

import pyarrow.parquet as pq

LIMIT, MODEL, YEARS = 64.5, "with moisture and wind", (2006, 2007, 2008, 2009)
A, B, C = "A, fixed chance", "B, limited days", "C, half must be right"
rain = {(r["target_label"], r["district"]): (r["imd_max_mm"], r["imerg_max_mm"]) for r in pq.read_table(
    "data/interim/model_table.parquet", columns=["target_label", "state", "district", "imd_max_mm", "imerg_max_mm", "fc3_mean_mm", "year"],
    filters=[("year", "<=", 2009), ("state", "==", "Kerala")]).to_pylist() if r["fc3_mean_mm"] is not None and r["fc3_mean_mm"] == r["fc3_mean_mm"]}
rows = pq.read_table("data/interim/extra_predictions.parquet", filters=[("threshold_mm", "==", LIMIT), ("model", "==", MODEL), ("evaluate", "<=", 2009)]).to_pylist()


def read(name):
    with open(f"reports/strong_signal_{name}.csv", newline="") as f:
        return list(csv.DictReader(f))


levels = {(r["rule"], int(r["evaluate"])): float(r["alert_level"]) for r in read("levels")}
scores = {(r["record"], r["rule"]): r for r in read("scores") if r["scope"] == "2006-2009"}
with open("reports/alert_levels.csv", newline="") as f:
    signal = {int(r["evaluate"]): float(r["alert_level"]) for r in csv.DictReader(f) if r["model"] == MODEL and r["weights"] == "equal"
              and float(r["target"]) == 0.1 and float(r["threshold_mm"]) == LIMIT}
good = True


def check(name, mine, theirs):
    global good
    match = abs(mine - float(theirs)) < 2e-6
    good &= match
    print(f"  {name}: {mine:.6f} (saved {theirs}) {'match' if match else 'DIFFERENT'}")


def level_for(method, old):
    """`old` holds (day, district, chance, event)."""
    if method == A:
        return 0.5
    if method == B:
        seasons = len({(d.year, k) for d, k, _, _ in old})
        return min(t for t in {c for _, _, c, _ in old} if sum(c >= t for _, _, c, _ in old) <= 10 * seasons)
    ok = {}
    for k in range(1, 20):
        on = [e for _, _, c, e in old if c >= k / 20]
        ok[k] = None if len(on) < 20 else 2 * sum(on) >= len(on)
    return min(k for k in ok if ok[k] and all(ok[j] is not False for j in range(k, 20))) / 20


pooled = defaultdict(list)
held_out = []
for year in YEARS:
    old, now = ([(r["target_label"], r["district"], r["chance"], rain[r["target_label"], r["district"]][0] >= LIMIT) for r in rows
                 if r["evaluate"] == year and r["role"] == role] for role in ("calibrate", "evaluate"))
    assert {d.year for d, *_ in old} == {year - 3, year - 2, year - 1} and {d.year for d, *_ in now} == {year}
    held_out += now
    limits = {}
    for district in {d for _, d in rain}:
        train = [v for (day, d), v in rain.items() if d == district and day.year < year - 3]
        limits[district] = sorted(b for _, b in train)[-sum(a >= LIMIT for a, _ in train)]  # as many IMERG events as IMD events
    print(year)
    for method in (A, B, C):
        level = max(level_for(method, old), signal[year])
        check(f"level {method}", level, levels[method, year])
        for day, district, chance, event in now:
            pooled["IMD", method].append((day, chance >= level, event))
            pooled["IMERG", method].append((day, chance >= level, rain[day, district][1] >= limits[district]))

passed = {}
for (record, method), made in pooled.items():
    print(f"{record}, {method}")
    number, last, k = {}, None, -1
    for day in sorted({d for d, _, e in made if e}):
        k += last is None or day - last > timedelta(days=2)
        number[day], last = k, day
    hit, size = defaultdict(int), defaultdict(int)
    for day, on, event in made:
        if event:
            size[number[day]] += 1
            hit[number[day]] += on
    on, right = sum(a for _, a, _ in made), sum(hit.values())
    saved = scores[record, method]
    check("false alarm ratio", 1 - right / on, saved["false_alarm_ratio"])
    check("miss rate per episode", sum(1 - hit[e] / size[e] for e in size) / len(size), saved["miss_rate_by_episode"])
    check("plain miss rate", 1 - right / sum(size.values()), saved["miss_rate"])
    check("days per district per season", on / (14 * len(YEARS)), saved["alerts_per_district_season"])
    if record == "IMD":
        passed[method] = 1 - right / on <= 0.5 and sum(v > 0 for v in hit.values()) >= 10
        print(f"  episodes with a correct signal: {sum(v > 0 for v in hit.values())} of {len(size)}; passes: {passed[method]}")

high = {(r["rule_a"], r["rule_b"]): max(float(r["miss_rate_by_episode_high_1w"]), float(r["miss_rate_by_episode_high_2w"]))
        for r in read("differences") if r["scope"] == "2006-2009" and r["record"] == "IMD"}
pick = None
for method in (A, B, C):
    if passed[method] and (pick is None or high[method, pick] < 0):
        pick = method
saved_pick = [r for r in read("choice") if r["picked"] == "True"]
good &= [r["rule"] for r in saved_pick] == ([pick] if pick else [])
print("rule picks:", pick)
if pick:
    check("frozen level", max(level_for(pick, held_out), *signal.values()), saved_pick[0]["frozen_level"])
print("ALL MATCH" if good else "SOMETHING DIFFERS")
