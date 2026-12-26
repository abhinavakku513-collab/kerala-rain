"""Download operational GEFSv12 forecasts for June-September 2021-2025. No observed rain is read.

    python scripts/get_operational.py             download; Ctrl+C stops it, the same command resumes it
    python scripts/get_operational.py --progress  how far it is; safe in a second window while it runs
    python scripts/get_operational.py --sample    only the 3 approved sample dates

Good files are kept, damaged ones are fetched again. If the connection drops, it waits and carries on.
Dates that failed are tried again at the end, then anything still missing is listed.
Keep the computer awake while it runs.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from kerala_rain.config import SEASON_MONTHS
from kerala_rain.gefs import date_path
from kerala_rain.gefs_operational import (
    BASE,
    LEADS,
    OPERATIONAL_DIR,
    OPERATIONAL_GAPS,
    OPERATIONAL_YEARS,
    download_operational,
    problem_with_operational,
)
from kerala_rain.observations import ROOT
from kerala_rain.windows import lagged_sources

LABELS = [d.date() for y in OPERATIONAL_YEARS for d in pd.date_range(f"{y}-01-01", f"{y}-12-31") if d.month in SEASON_MONTHS]
STARTS = sorted({init for label in LABELS for init, lead in lagged_sources(label) if lead in LEADS})
SAMPLE = [date(2021, 7, 10), date(2023, 7, 10), date(2025, 7, 10)]
LOG = ROOT / "reports" / "operational_download_log.csv"
MB_A_START, SECONDS_A_START = 22.7, 10.4  # measured on the 3 sample dates, 2026-12-26
ROUNDS = 3              # tries over the dates that failed
CHECK_EVERY = 30        # seconds between looks at a lost connection
LONGEST_WAIT = 3 * 3600
NOTE_EVERY = 25


def online() -> bool:
    try:
        return requests.get(BASE, params={"list-type": 2, "max-keys": 1}, timeout=15).ok
    except requests.RequestException:
        return False


def wait_for_connection() -> bool:
    """True once the archive answers again. False if it stays away too long."""
    print(f"Connection lost. Checking every {CHECK_EVERY} seconds; finished dates are safe.", flush=True)
    for _ in range(LONGEST_WAIT // CHECK_EVERY):
        if online():
            print("Connection is back.", flush=True)
            return True
        time.sleep(CHECK_EVERY)
    return False


def fetch_one(init: date, folder: Path) -> dict:
    """One log row. After a lost connection the same date is tried again."""
    row = download_operational([init], folder).iloc[0].to_dict()
    while row["status"] == "failed" and not online():
        if not wait_for_connection():
            raise ConnectionError("the archive did not answer for 3 hours")
        row = download_operational([init], folder).iloc[0].to_dict()
    return row


def run(wanted: list[date], log_file: Path = LOG, folder: Path = OPERATIONAL_DIR) -> pd.DataFrame:
    """One log row per wanted date. The log is written even when the run is stopped."""
    todo = [i for i in wanted if i not in OPERATIONAL_GAPS and problem_with_operational(i, folder)]
    rows = {i: {"init_date": i, "status": "source gap", "reason": OPERATIONAL_GAPS[i]} if i in OPERATIONAL_GAPS
            else {"init_date": i, "status": "not reached", "reason": ""} if i in set(todo)
            else {"init_date": i, "status": "ok", "reason": "kept"} for i in wanted}
    print(f"{len(wanted)} start dates; {len(wanted) - len(todo)} already done or known gaps; {len(todo)} to fetch, "
          f"about {len(todo) * MB_A_START / 1000:.1f} GB", flush=True)
    try:
        for turn in range(1, ROUNDS + 1):
            if turn > 1 and todo:
                print(f"--- trying {len(todo)} failed dates again, round {turn} of {ROUNDS}", flush=True)
            begun = time.perf_counter()
            for n, init in enumerate(todo, 1):
                rows[init] = fetch_one(init, folder)
                if n % NOTE_EVERY == 0:
                    print(f"--- {n} of {len(todo)}; about {(time.perf_counter() - begun) / n * (len(todo) - n) / 60:.0f} minutes left", flush=True)
            todo = [i for i in todo if rows[i]["status"] == "failed"]  # "missing" means NOAA has no such file: no use retrying now
    finally:
        log = pd.DataFrame(rows.values(), columns=["init_date", "status", "reason", "megabytes", "seconds"])
        log_file.parent.mkdir(parents=True, exist_ok=True)
        log.to_csv(log_file, index=False, float_format="%.3f")
    return log


def report(log: pd.DataFrame) -> int:
    """Print what is still missing. Returns 0 only if every date is ready or a known gap."""
    print("\n" + log["status"].value_counts().to_string())
    left = log[~log["status"].isin(["ok", "source gap"])]
    if left.empty:
        print("DONE: every date is ready. Nothing is missing.")
        return 0
    print(f"NOT DONE: {len(left)} dates are missing:")
    print(left[["init_date", "status", "reason"]].to_string(index=False) + "\nRun the same command again to retry these.")
    return 1


def show_progress(wanted: list[date], folder: Path = OPERATIONAL_DIR) -> None:
    """Counts finished files only. The download itself checks their contents."""
    paths = {i: date_path(i, folder) for i in wanted}
    done = {i: p.stat() for i, p in paths.items() if p.is_file()}
    left = len(wanted) - len(done) - sum(i in OPERATIONAL_GAPS and i not in done for i in wanted)
    print(f"{len(done)} of {len(wanted)} start dates saved ({len(done) / len(wanted):.0%}), {sum(s.st_size for s in done.values()) / 1e6:.0f} MB on disk")
    total, have = Counter(i.year for i in wanted), Counter(i.year for i in done)
    print("\n".join(f"  {y}: {have[y]} of {total[y]}" for y in sorted(total)))
    if done:
        print(f"Last date saved {(time.time() - max(s.st_mtime for s in done.values())) / 60:.0f} minutes ago")
    print(f"{left} left: about {left * MB_A_START / 1000:.1f} GB and {left * SECONDS_A_START / 3600:.1f} hours at the sample's speed"
          if left else "Every date is saved. The download command confirms their contents.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--progress", action="store_true")
    choice.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    if args.progress:
        show_progress(STARTS)
        return 0
    try:
        log = run(SAMPLE, LOG.with_name("operational_sample_log.csv")) if args.sample else run(STARTS)
    except KeyboardInterrupt:
        print("\nStopped. Finished dates are safe. Run the same command to resume.")
        return 130
    except ConnectionError as err:
        print(f"\nStopped: {err}. Finished dates are safe. Run the same command to resume.")
        return 1
    return report(log)


if __name__ == "__main__":
    sys.exit(main())
