"""Find the byte ranges we need, so we never download whole global files."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from .windows import Bucket, needed_buckets

BASE = "https://noaa-gefs-retrospective.s3.amazonaws.com"
MEMBERS = ("c00", "p01", "p02", "p03", "p04")  # ignore p05-p10 on weekly 11-member days


@dataclass(frozen=True)
class Message:
    bucket: Bucket
    start: int
    end: int | None  # None means "to the end of the file"

    @property
    def header(self) -> dict[str, str]:
        return {"Range": f"bytes={self.start}-{'' if self.end is None else self.end}"}


def apcp_url(init: date, member: str) -> str:
    if member not in MEMBERS:
        raise ValueError(f"unexpected member {member}")
    s = init.strftime("%Y%m%d") + "00"
    return (f"{BASE}/GEFSv12/reforecast/{init.year}/{s}/{member}/"
            f"Days%3A1-10/apcp_sfc_{s}_{member}.grib2")


_ACC = re.compile(r"^(\d+)-(\d+) hour acc")


def parse_idx(text: str) -> list[Message]:
    """Parse a wgrib2-style .idx file into APCP messages."""
    rows = [ln.split(":") for ln in text.strip().splitlines() if ln.strip()]
    out = []
    for i, row in enumerate(rows):
        if len(row) < 6 or row[3] != "APCP":
            continue
        m = _ACC.match(row[5])
        if not m:
            raise ValueError(f"unrecognised accumulation text: {row[5]!r}")
        end = int(rows[i + 1][1]) - 1 if i + 1 < len(rows) else None
        out.append(Message((int(m[1]), int(m[2])), int(row[1]), end))
    return out


def select(messages: list[Message], lead: int) -> list[Message]:
    need = needed_buckets(lead)
    wanted = [m for m in messages if m.bucket in need]
    got = {m.bucket: m for m in wanted}
    if len(got) != len(wanted):
        raise ValueError("the index lists the same bucket more than once")
    if set(got) != need:
        raise KeyError(f"index lacks buckets {sorted(need - set(got))}")
    return [got[b] for b in sorted(need)]
