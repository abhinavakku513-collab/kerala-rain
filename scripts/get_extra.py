"""Download precipitable water, CAPE and 850 hPa wind at forecast hour 39. No other field, and no observed rain.

    python scripts/get_extra.py --test-years --plan      what is left for 2010-2019, with size; downloads nothing
    python scripts/get_extra.py --test-years             download; Ctrl+C stops it, the same command resumes it
    python scripts/get_extra.py --test-years --limit 3   stop after fetching 3 dates (a trial)

Without --test-years the same commands serve 2000-2009.

Good files are kept, damaged ones are fetched again. Keep the computer awake while it runs.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from get_gefs import STARTS

from kerala_rain.extra_fields import EXTRA_GAPS, download_extra, extra_path, load_extra
from kerala_rain.gefs import KNOWN_GAPS, problem_in
from kerala_rain.observations import ROOT
from kerala_rain.splits import DEV_YEARS, TEST_YEARS

# The known gap has no rain forecast, so its rows are not in the model table.
WANTED, WANTED_TEST = ([init for init, leads in STARTS if 2 in leads and init.year in years and init not in KNOWN_GAPS] for years in (DEV_YEARS, TEST_YEARS))
LOG, LOG_TEST = (ROOT / "reports" / name for name in ("extra_download_log.csv", "extra_download_log_2010_2019.csv"))
MB_A_START = 9.4  # measured on 3 trial dates, index files included
NOTE_EVERY = 25


def unfinished(wanted: list) -> list:
    """Recorded source gaps are not counted: NOAA cannot supply them."""
    return [i for i in wanted if i not in EXTRA_GAPS and problem_in(extra_path(i), lambda i=i: load_extra(i))]


def run(wanted: list, unready: list, log_file: Path, limit: int | None = None) -> pd.DataFrame:
    """One log row per wanted date. The log is written even when the run is stopped."""
    rows, begun, todo = {}, time.perf_counter(), unready[:limit]
    try:
        for n, init in enumerate(todo, 1):
            rows[init] = download_extra([init]).iloc[0].to_dict()
            if n % NOTE_EVERY == 0:
                print(f"--- {n} of {len(todo)}; about {(time.perf_counter() - begun) / n * (len(todo) - n) / 60:.0f} minutes left", flush=True)
    finally:
        fresh = set(unready)
        rows |= {i: {"init_date": i, "status": "source gap", "reason": EXTRA_GAPS[i]} for i in wanted if i in EXTRA_GAPS}
        log = pd.DataFrame([rows.get(i, {"init_date": i, "status": "not reached" if i in fresh else "ok", "reason": "" if i in fresh else "kept"})
                            for i in wanted], columns=["init_date", "status", "reason", "megabytes", "seconds"])
        log.to_csv(log_file, index=False, float_format="%.3f")
    return log


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-years", action="store_true", help="2010-2019 instead of 2000-2009")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    wanted, log_file = (WANTED_TEST, LOG_TEST) if args.test_years else (WANTED, LOG)
    todo, gaps = unfinished(wanted), sum(i in EXTRA_GAPS for i in wanted)
    print(f"{len(wanted)} start dates, {wanted[0]} to {wanted[-1]}; {len(wanted) - len(todo) - gaps} already good, {gaps} source gap, {len(todo)} to fetch, "
          f"about {len(todo) * MB_A_START / 1000:.1f} GB", flush=True)
    if args.plan:
        return 0
    try:
        log = run(wanted, todo, log_file, args.limit)
    except KeyboardInterrupt:
        print("\nStopped. Finished dates are safe. Run the same command to resume.")
        return 130
    left = unfinished(wanted)
    print(log["status"].value_counts().to_string())
    bad = log[log["status"].isin(["missing", "failed"])]
    if len(bad):
        print(bad[["init_date", "status", "reason"]].to_string(index=False) + "\nRun the same command again to retry these.")
    print("DONE: every date is ready." if not left else f"{len(left)} dates still to fetch.")
    return int(bool(left))


if __name__ == "__main__":
    sys.exit(main())
