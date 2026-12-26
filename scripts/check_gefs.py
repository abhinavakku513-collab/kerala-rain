"""After get_gefs.py: one file per year, completeness checks, and the shift test on 2006-2009.

    python scripts/check_gefs.py               combine and check
    python scripts/check_gefs.py --redownload  fetch 20 random dates again and compare exactly

Forecast rain from 2010-2019 is only checked for gaps, copies and odd values. It is never
compared with observations here. No gap is filled.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import geopandas as gpd
import numpy as np
import pandas as pd
from gate_b import shift_table
from get_gefs import LEADS, LOG, STARTS

from kerala_rain import gefs
from kerala_rain.config import MAIN_LEAD, SEED
from kerala_rain.districts import cell_table, study_districts
from kerala_rain.gefs_index import MEMBERS
from kerala_rain.imerg import BOTH_FILE
from kerala_rain.observations import (
    BOUNDARY_FILE,
    GRID_LATS,
    GRID_LONS,
    ROOT,
    YEARS,
    district_daily,
)
from kerala_rain.splits import DEV_YEARS

REPORTS = ROOT / "reports"
SHIFT_YEARS = (2006, 2007, 2008, 2009)
SHIFT_GROUPS = {"2006-2009": SHIFT_YEARS, **{str(y): (y,) for y in SHIFT_YEARS}}
WORKERS = 4
SAMPLE = 20
ODD = 3.5  # robust z-score: distance from the median year, in scaled median deviations


def combine(year: int) -> dict:
    """Write the year's file and return its checks."""
    data = gefs.season_year(year, LEADS)
    gefs.save(data, gefs.year_path(year))
    rain = data["rain_mm"].values
    row: dict = {"year": year, "rain_days": data.sizes["target_label"]}
    for k, lead in enumerate(LEADS):
        v = rain[k]
        gone = np.isnan(v).all(axis=(1, 2, 3))
        if np.isnan(v[~gone]).any():
            raise ValueError(f"{year}, lead {lead}: a rain day is only partly missing")
        same_member = sum(int((v[~gone][:, i] == v[~gone][:, j]).all(axis=(1, 2)).sum())
                          for i in range(len(MEMBERS)) for j in range(i))
        same_day = int((np.diff(v, axis=0) == 0).all(axis=(2, 3)).sum())
        row |= {f"lead{lead}_missing": int(gone.sum()), f"lead{lead}_copied_members": same_member,
                f"lead{lead}_copied_days": same_day, f"lead{lead}_min_mm": np.nanmin(v) if not gone.all() else np.nan,
                f"lead{lead}_max_mm": np.nanmax(v) if not gone.all() else np.nan,
                f"lead{lead}_mean_mm": np.nanmean(v) if not gone.all() else np.nan}
    return row


def odd_years(values: pd.Series) -> pd.Series:
    """True where a year sits far from the median year."""
    gap = (values - values.median()).abs()
    return gap / (1.4826 * gap.median()) > ODD


def date_counts(log: pd.DataFrame) -> pd.DataFrame:
    """Start dates by year and status, from the files on disk. The log only gives the reason."""
    why = log.set_index(log["init_date"].astype(str))["status"]
    status = []
    for init, leads in STARTS:
        problem = gefs.problem_with(init, leads)
        logged = why.get(str(init), "not reached")
        if problem is None:
            now = "ok"
        elif init in gefs.KNOWN_GAPS:
            now = "source gap"
        else:
            now = logged if logged in ("missing", "failed", "not reached") else "damaged"
        status.append({"year": init.year, "status": now})
    table = pd.DataFrame(status).value_counts().unstack(fill_value=0)
    table = table.reindex(columns=["ok", *sorted(set(table.columns) - {"ok"} | {"source gap", "missing", "failed"})], fill_value=0)
    table.insert(0, "expected", table.sum(axis=1))
    return table


def shift_forecast(cells: pd.DataFrame) -> pd.DataFrame:
    """District means of the lead 2 ensemble mean, 2006-2009 only."""
    if not set(SHIFT_YEARS) <= set(DEV_YEARS):
        raise PermissionError("the shift test may only use development years")
    parts = []
    for year in SHIFT_YEARS:
        rain = gefs.load_year_file(year)["rain_mm"].sel(lead=MAIN_LEAD, drop=True)
        rain = rain.mean("member", skipna=False).rename(target_label="time")
        parts.append(district_daily(rain, cells).rename(columns={"imd_label": "target_label"}).assign(lead=MAIN_LEAD))
    return pd.concat(parts, ignore_index=True)


def redownload() -> int:
    """Fetch random dates again. Every stored value must be identical."""
    there = [s for s in STARTS if s[0] not in gefs.KNOWN_GAPS]
    pick = np.random.default_rng(SEED).choice(len(there), SAMPLE, replace=False)
    rows = []
    for init, leads in (there[k] for k in sorted(pick)):
        new, old = gefs.fetch_date(init, leads), gefs.load_date(init, leads)
        hours = [list(zip(d["start_hour"].values, d["end_hour"].values, strict=True)) for d in (new, old)]
        old = old.isel(bucket=[hours[1].index(b) for b in hours[0]])  # pilot files also hold lead 1
        same = all(np.array_equal(new[k].values, old[k].values) for k in ("rain_mm", "message_bytes", "step_mm"))
        rows.append({"init_date": init, "values": new["rain_mm"].size, "identical": same})
        print(init, "identical" if same else "DIFFERENT", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(REPORTS / "gefs_redownload_check.csv", index=False)
    print(f"{int(table['identical'].sum())} of {len(table)} identical")
    return int(not table["identical"].all())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--redownload", action="store_true")
    if parser.parse_args().redownload:
        return redownload()

    log = pd.read_csv(LOG)
    counts = date_counts(log)
    counts.to_csv(REPORTS / "gefs_dates_by_year.csv")
    print(f"Start dates\n{counts.to_string()}\n{counts.sum().to_string()}")
    lost = log[log["status"] != "ok"]
    print(f"\nNot ok in the log: {len(lost)}\n{lost[['init_date', 'status', 'reason']].to_string(index=False) if len(lost) else ''}")
    if counts["expected"].sum() - counts["ok"].sum() > counts[["source gap", "missing", "failed"]].sum().sum():
        raise SystemExit("STOP: some dates were never tried or are damaged. Run get_gefs.py again.")

    with ProcessPoolExecutor(WORKERS) as pool:
        checks = pd.DataFrame(list(pool.map(combine, YEARS)))
    for lead in LEADS:
        checks[f"lead{lead}_odd"] = odd_years(checks[f"lead{lead}_mean_mm"]) | odd_years(checks[f"lead{lead}_max_mm"])
    checks.to_csv(REPORTS / "gefs_yearly_checks.csv", index=False, float_format="%.3f")
    print(f"\nWhole box, mm per rain day\n{checks.round(2).T.to_string()}")

    print("\nRain days with no forecast (left empty, never filled)")
    print("\n".join(m for y in YEARS if (m := gefs.load_year_file(y).attrs["missing"])) or "none")

    cells = cell_table(study_districts(gpd.read_file(BOUNDARY_FILE)), GRID_LATS, GRID_LONS)
    both = pd.read_parquet(BOTH_FILE)
    table = shift_table(shift_forecast(cells), both[both["imd_label"].dt.year.isin(DEV_YEARS)], SHIFT_GROUPS)
    table.to_csv(REPORTS / "gefs_shift_test_2006_2009.csv", float_format="%.5f")
    print(f"\nShift test\n{table.round(3).to_string()}")
    if table.loc["Kerala, IMD, lead 2, 2006-2009", "highest_shift"] != 0:
        raise SystemExit("STOP: shift 0 does not win overall. Do not shift dates; find the reason first.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
