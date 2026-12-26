"""Pilot download: GEFS starts from 1 July to 31 August, 2005 and 2008, leads 1 to 3.

    python scripts/gefs_pilot.py            download; stop with Ctrl+C and rerun to resume
    python scripts/gefs_pilot.py --timing   3 dates, lead 2 alone and leads 2 and 3, not kept
    python scripts/gefs_pilot.py --sizes    index files only: message sizes across 2000-2019
    python scripts/gefs_pilot.py --project  full-download size and time, from the two files above
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd

from kerala_rain.config import SEASON_MONTHS
from kerala_rain.gefs import WORKERS, download, new_session, plan
from kerala_rain.gefs_index import MEMBERS
from kerala_rain.observations import ROOT, YEARS
from kerala_rain.windows import lagged_sources

PILOT_YEARS = (2005, 2008)
PILOT_LEADS = (1, 2, 3)
PILOT_INITS = [d.date() for y in PILOT_YEARS for d in pd.date_range(f"{y}-07-01", f"{y}-08-31")]
LOG = ROOT / "reports" / "gefs_pilot_log.csv"
TIMING = ROOT / "reports" / "gefs_timing.csv"
SIZES = ROOT / "reports" / "gefs_index_sizes.csv"
PROJECTION = ROOT / "reports" / "gefs_projection.csv"
TIMING_INITS = [date(2005, 7, 10), date(2005, 8, 20), date(2008, 7, 25)]
OPTIONS = {"lead 2": (2,), "leads 2 and 3": (2, 3)}


def timing() -> None:
    rows = []
    for name, leads in OPTIONS.items():
        with tempfile.TemporaryDirectory() as folder:
            rows.append(download(TIMING_INITS, leads, Path(folder)).assign(option=name))
    pd.concat(rows).to_csv(TIMING, index=False, float_format="%.3f")


def sizes() -> None:
    """Bytes needed on the 15th of each season month, every year. No rain values are read."""
    inits = [date(y, m, 15) for y in YEARS for m in SEASON_MONTHS]
    with new_session() as session, ThreadPoolExecutor(WORKERS) as pool:
        def one(job: tuple[date, str, str]) -> dict:
            init, member, option = job
            messages, index = plan(session, init, member, OPTIONS[option])
            return {"init_date": init, "member": member, "option": option,
                    "bytes": index + sum(m.end - m.start + 1 for m in messages.values())}
        table = pd.DataFrame(list(pool.map(one, [(d, m, o) for d in inits for m in MEMBERS for o in OPTIONS])))
    table.to_csv(SIZES, index=False)
    print(table.groupby(["init_date", "option"])["bytes"].sum().div(1e6).unstack().describe().round(2).to_string())


def season_starts(leads: tuple[int, ...]) -> list[tuple[date, tuple[int, ...]]]:
    """Every start date whose rain day falls in June-September, with the leads it must supply."""
    labels = [d.date() for y in YEARS for d in pd.date_range(f"{y}-06-01", f"{y}-09-30")]
    needed: dict[date, list[int]] = {}
    for label in labels:
        for init, lead in lagged_sources(label):
            if lead in leads:
                needed.setdefault(init, []).append(lead)
    return [(init, tuple(sorted(use))) for init, use in sorted(needed.items())]


def project() -> None:
    """A start that supplies only one of leads 2 and 3 is costed as a lead 2 start."""
    size = pd.read_csv(SIZES).groupby(["option", "init_date"])["bytes"].sum().groupby("option").mean() / 1e6
    seconds = pd.read_csv(TIMING).groupby("option")["seconds"].agg(["mean", "min", "max"])
    rows = []
    for option, leads in OPTIONS.items():
        starts = season_starts(leads)
        kinds = pd.Series([option if use == leads else "lead 2" for _, use in starts]).value_counts()
        rows.append({"option": option, "start_dates": len(starts), "mb_per_start": size[option],
                     "total_gb": sum(n * size[k] for k, n in kinds.items()) / 1000,
                     **{f"hours_{c}": sum(n * seconds.loc[k, c] for k, n in kinds.items()) / 3600 for c in seconds}})
    table = pd.DataFrame(rows)
    table["compared_with_25_gb"] = table["total_gb"] / 25
    table.to_csv(PROJECTION, index=False, float_format="%.3f")
    print(table.round(2).to_string(index=False))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--timing", action="store_true")
    choice.add_argument("--sizes", action="store_true")
    choice.add_argument("--project", action="store_true")
    args = parser.parse_args()
    if args.timing:
        timing()
        return 0
    if args.sizes:
        sizes()
        return 0
    if args.project:
        project()
        return 0
    log = download(PILOT_INITS, PILOT_LEADS)
    log.to_csv(LOG, index=False, float_format="%.3f")
    print(log["status"].value_counts().to_string())
    return int((log["status"] != "ok").any())


if __name__ == "__main__":
    sys.exit(main())
