"""Check the borrowing headline numbers by hand from the saved predictions. Uses none of the project's own code.

    python scripts/recompute_borrowing.py      (run score_borrowing.py first)
"""
import csv
from collections import defaultdict

import pyarrow.parquet as pq

LIMIT, RATIO = 64.5, 1.5
table = pq.read_table("data/interim/model_table.parquet", columns=["target_label", "state", "district", "imd_max_mm", "imerg_max_mm", "year", *(c for c in pq.read_schema("data/interim/model_table.parquet").names if c.startswith("fc3"))],
                      filters=[("year", "in", list(range(2000, 2010))), ("state", "==", "Kerala")]).to_pylist()
rain = {(r["target_label"], r["district"]): (r["imd_max_mm"], r["imerg_max_mm"], r["year"]) for r in table if all(v is not None and str(v) != "nan" for v in r.values())}

fair = {}  # IMERG limit: the k-th largest training value, where k is the number of IMD events
for last in range(2006, 2010):
    for district in {d for _, d in rain}:
        train = [(a, b) for (_, d), (a, b, y) in rain.items() if d == district and y <= last - 4]
        k = sum(a >= LIMIT for a, _ in train)
        limit = sorted((b for _, b in train), reverse=True)[k - 1] if k else None
        if limit is None or limit <= 0 or sum(b >= limit for _, b in train) > RATIO * k:
            raise SystemExit(f"STOP: no fair IMERG limit for {district} in the {last} split, which this script does not handle")
        fair[last, district] = limit

with open("reports/borrowing_alert_levels.csv", newline="") as f:
    levels = {(r["kind"], r["model"], int(r["evaluate"])): float(r["alert_level"]) for r in csv.DictReader(f) if float(r["threshold_mm"]) == LIMIT}
square, size, missed, seen = (defaultdict(float) for _ in range(4))
for r in pq.read_table("data/interim/borrowing_predictions.parquet", filters=[("threshold_mm", "==", LIMIT), ("role", "==", "evaluate")]).to_pylist():
    a, b, _ = rain[r["target_label"], r["district"]]
    imd, imerg = a >= LIMIT, b >= fair[r["evaluate"], r["district"]]
    who = (r["kind"], r["model"])
    quiet = r["chance"] < levels[(*who, r["evaluate"])] - 5e-7  # levels are saved to 6 decimals
    for record, event in (("IMD", imd), ("IMERG", imerg)):
        square[(*who, record)] += (r["chance"] - event) ** 2
        size[(*who, record)] += 1
    group = "both records" if imd and imerg else "IMD only" if imd else "IMERG only" if imerg else None
    if group:
        seen[(*who, group)] += 1
        missed[(*who, group)] += quiet

bad = 0
with open("reports/borrowing_scores.csv", newline="") as f:
    for r in csv.DictReader(f):
        key = (r["kind"], r["model"], r["record"])
        if float(r["threshold_mm"]) == LIMIT and r["scope"] == "2006-2009" and key in size:
            bad += abs(square[key] / size[key] - float(r["brier"])) > 2e-6 or int(size[key]) != int(r["district_days"])
with open("reports/borrowing_misses_by_agreement.csv", newline="") as f:
    for r in csv.DictReader(f):
        key = (r["kind"], r["model"], r["event_seen_by"])
        if float(r["threshold_mm"]) == LIMIT and key in seen:
            bad += seen[key] != float(r["events"]) or missed[key] != float(r["missed"])
print(f"{len(size)} Brier scores and {len(seen)} miss counts worked out again at {LIMIT} mm; different: {bad}")
if bad or len(size) != 52 or len(seen) != 78:
    raise SystemExit("STOP: a number does not match")
