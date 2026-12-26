"""How big would moisture, CAPE and 850 hPa wind be? Reads small index files only; downloads no field.

    python scripts/measure_extra_size.py
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from itertools import pairwise

import pandas as pd
from get_gefs import STARTS

from kerala_rain.gefs import WORKERS, get_bytes, new_session
from kerala_rain.gefs_index import MEMBERS, apcp_url
from kerala_rain.observations import ROOT
from kerala_rain.splits import DEV_YEARS

FIELDS = {"pwat_eatm": "PWAT", "cape_sfc": "CAPE", "ugrd_pres": "UGRD:850 mb"}
OPTIONS = {"one hour (39, mid-window)": (39,), "every 6 hours (30, 36, 42, 48)": (30, 36, 42, 48), "every 3 hours (27 to 51)": tuple(range(27, 52, 3))}
SAMPLE = [date(y, m, 15) for y, m in ((2000, 6), (2001, 7), (2002, 8), (2004, 9), (2005, 7), (2007, 6), (2008, 8), (2009, 9))]
OUT = ROOT / "reports" / "extra_fields_size.csv"


def sizes(text: str, wanted: str) -> dict[int, int]:
    """Bytes by forecast hour. The last message has no end in the index, so it is left out."""
    lines = [line.split(":") for line in text.strip().splitlines()]
    out = {}
    for here, after in pairwise(lines):
        hour = re.match(r"^(\d+) hour fcst", here[5])
        if hour and ":".join(here[3:5]).startswith(wanted):
            out[int(hour[1])] = int(after[1]) - int(here[1])
    return out


def main() -> None:
    session = new_session()

    def one(job: tuple[date, str, str]) -> list[dict]:
        init, member, field = job
        text = get_bytes(session, apcp_url(init, member).replace("apcp_sfc", field) + ".idx").decode("ascii")
        found = sizes(text, FIELDS[field])
        return [{"init_date": init, "member": member, "field": field, "option": name, "bytes": sum(found[h] for h in hours)} for name, hours in OPTIONS.items()]

    with ThreadPoolExecutor(WORKERS) as pool:
        rows = [r for part in pool.map(one, [(d, m, f) for d in SAMPLE for m in MEMBERS for f in FIELDS]) for r in part]
    table = pd.DataFrame(rows)
    table.to_csv(OUT, index=False)
    starts = [init for init, leads in STARTS if 2 in leads]
    dev = sum(d.year in DEV_YEARS for d in starts)
    each = table.groupby(["option", "init_date", "field"])["bytes"].sum().unstack().div(1e6)
    print(each.groupby("option").mean().round(2).to_string())
    for name, mb in each.sum(axis=1).groupby("option").mean().items():
        requests = len(OPTIONS[name]) * len(MEMBERS) * len(FIELDS)
        print(f"{name}: {mb:.1f} MB and {requests} requests a start; 2000-2009 {dev} starts {mb * dev / 1000:.1f} GB; 2000-2019 {len(starts)} starts {mb * len(starts) / 1000:.1f} GB")


if __name__ == "__main__":
    main()
