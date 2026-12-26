"""Download GEFS leads 2 and 3 for every June-September rain day, 2000-2019.

    python scripts/get_gefs.py --plan      what is left, with size and time; downloads nothing
    python scripts/get_gefs.py             download; Ctrl+C stops it, the same command resumes it
    python scripts/get_gefs.py --limit 3   stop after fetching 3 dates (a trial)

Good files are kept, damaged ones are fetched again. Keep the computer awake while it runs.
"""
from __future__ import annotations

import argparse
import sys
import time

import pandas as pd
from gefs_pilot import SIZES, TIMING, season_starts

from kerala_rain.gefs import KNOWN_GAPS, download, problem_with
from kerala_rain.observations import ROOT

LEADS = (2, 3)  # lead 3 gives the previous day's forecast for the same rain day
STARTS = season_starts(LEADS)  # 40 starts at the season's edges supply only one lead
LOG = ROOT / "reports" / "gefs_download_log.csv"
NOTE_EVERY = 25


def show_plan() -> None:
    bad = [(init, use) for init, use in STARTS if problem_with(init, use)]
    gaps = [init for init, _ in bad if init in KNOWN_GAPS]
    todo = [use for init, use in bad if init not in KNOWN_GAPS]
    size = pd.read_csv(SIZES).groupby(["option", "init_date"])["bytes"].sum().groupby("option").mean() / 1e9
    seconds = pd.read_csv(TIMING).groupby("option")["seconds"].mean()
    names = ["leads 2 and 3" if use == LEADS else "lead 2" for use in todo]
    print(f"{len(STARTS)} start dates, {STARTS[0][0]} to {STARTS[-1][0]}; {len(STARTS) - len(bad)} already good, "
          f"{len(gaps)} known source gaps, {len(todo)} to fetch")
    for init in gaps:
        print(f"skipped: {init}: {KNOWN_GAPS[init]}")
    print(f"about {sum(size[n] for n in names):.1f} GB and {sum(seconds[n] for n in names) / 3600:.1f} hours")


def run(limit: int | None) -> pd.DataFrame:
    """One log row per date reached. The log is written even when the run is stopped."""
    rows, fetched, begun = [], 0, time.perf_counter()
    try:
        for n, (init, leads) in enumerate(STARTS, 1):
            if limit is not None and fetched >= limit:
                break
            wanted = problem_with(init, leads) is not None
            if not wanted:
                rows.append({"init_date": init, "status": "ok", "reason": ""})
                continue
            rows.append(download([init], leads).iloc[0].to_dict())
            if init in KNOWN_GAPS:
                continue
            fetched += 1
            if fetched % NOTE_EVERY == 0:
                each = (time.perf_counter() - begun) / fetched
                print(f"--- {n} of {len(STARTS)} dates; at most {each * (len(STARTS) - n) / 3600:.1f} hours left", flush=True)
    finally:
        done = {r["init_date"] for r in rows}
        rows += [{"init_date": i, "status": "not reached", "reason": ""} for i, _ in STARTS if i not in done]
        log = pd.DataFrame(rows, columns=["init_date", "status", "reason", "megabytes", "seconds"])
        log.to_csv(LOG, index=False, float_format="%.3f")
    return log


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.plan:
        show_plan()
        return 0
    try:
        log = run(args.limit)
    except KeyboardInterrupt:
        print("\nStopped. Finished dates are safe. Run the same command to resume.")
        return 130
    print(log["status"].value_counts().to_string())
    for row in log[log["status"] == "source gap"].itertuples():
        print(f"Skipped, known source gap: {row.init_date}: {row.reason}")
    bad = log[log["status"].isin(["missing", "failed"])]
    if len(bad):
        print(bad[["init_date", "status", "reason"]].to_string(index=False))
        print("Run the same command again to retry these.")
    return int((~log["status"].isin(["ok", "source gap"])).any())


if __name__ == "__main__":
    sys.exit(main())
