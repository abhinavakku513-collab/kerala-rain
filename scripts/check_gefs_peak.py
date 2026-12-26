"""Trace the largest lead 2 forecast of a year back to NOAA's own GRIB messages.

Forecast files only. No observed rain is read, so this is allowed for the locked years.

    python scripts/check_gefs_peak.py            the 2011 value found in Phase 3 (927.3 mm)
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd

from kerala_rain import gefs
from kerala_rain.config import MAIN_LEAD
from kerala_rain.districts import cell_table, study_districts
from kerala_rain.gefs_index import MEMBERS, apcp_url
from kerala_rain.model_table import district_masks
from kerala_rain.observations import BOUNDARY_FILE, GRID_LATS, GRID_LONS, ROOT
from kerala_rain.windows import bucket_terms

YEAR = 2011
BUCKETS = ROOT / "reports" / "gefs_peak_buckets.csv"
AROUND = ROOT / "reports" / "gefs_peak_neighbours.csv"


def find_peak(year: int) -> tuple[pd.Timestamp, pd.Timestamp, int, int, int, float]:
    """(start date, rain day, member, lat and lon positions, mm) from the yearly file."""
    data = gefs.load_year_file(year).sel(lead=MAIN_LEAD)
    rain = data["rain_mm"].values
    t, m, i, j = np.unravel_index(np.nanargmax(rain), rain.shape)
    return pd.Timestamp(data["init_date"].values[t]), pd.Timestamp(data["target_label"].values[t]), m, i, j, float(rain[t, m, i, j])


def bucket_table(init, m: int, i: int, j: int) -> pd.DataFrame:
    """The six signed buckets of one cell: as saved, and decoded again from a fresh NOAA download."""
    saved = gefs.load_date(init, (MAIN_LEAD,))
    hours = list(zip(saved["start_hour"].values.tolist(), saved["end_hour"].values.tolist(), strict=True))
    rows = []
    with gefs.new_session() as session:
        ranges, _ = gefs.plan(session, init, MEMBERS[m], (MAIN_LEAD,))
        for sign, bucket in bucket_terms(MAIN_LEAD):
            raw = gefs.get_bytes(session, apcp_url(init, MEMBERS[m]), ranges[bucket])
            fresh, step = gefs.decode(raw, init, MEMBERS[m], bucket)
            old = saved["rain_mm"].values[m, hours.index(bucket)]
            rows.append({"sign": sign, "start_hour": bucket[0], "end_hour": bucket[1], "saved_mm": old[i, j],
                         "noaa_mm": fresh[i, j], "step_mm": step, "message_bytes": len(raw),
                         "whole_box_identical": np.array_equal(old, fresh.astype("f4")),
                         "box_rank": int((fresh > fresh[i, j]).sum()) + 1})
    return pd.DataFrame(rows)


def main() -> None:
    init, label, m, i, j, peak = find_peak(YEAR)
    print(f"{peak:.3f} mm: start {init:%Y-%m-%d}, rain day {label:%Y-%m-%d}, member {MEMBERS[m]}, "
          f"{gefs.LATS[i]}N {gefs.LONS[j]}E\n{apcp_url(init.date(), MEMBERS[m])}")
    table = bucket_table(init.date(), m, i, j)
    table.to_csv(BUCKETS, index=False, float_format="%.4f")
    print(table.to_string(index=False))
    print(f"signed sum from NOAA's messages: {(table['sign'] * table['noaa_mm']).sum():.3f} mm")

    rain = gefs.daily_rain(gefs.load_date(init.date(), (MAIN_LEAD,)), MAIN_LEAD)
    near = rain[:, max(i - 2, 0):i + 3, max(j - 2, 0):j + 3]
    near.to_dataframe("rain_mm").reset_index()[["member", "lat", "lon", "rain_mm"]].to_csv(
        AROUND, index=False, float_format="%.3f")
    print(f"\nMember {MEMBERS[m]}, 24 hours, mm\n{near[m].to_pandas().iloc[::-1].round(1).to_string()}")
    print("\nSame cell, and the highest within 0.5 degrees, for each member")
    for k, name in enumerate(MEMBERS):
        print(f"{name}: {float(rain[k, i, j]):.1f}, {float(near[k].max()):.1f}")

    cells = cell_table(study_districts(gpd.read_file(BOUNDARY_FILE)), GRID_LATS, GRID_LONS)
    print("\nDistricts whose features use this cell")
    for (state, district), group in cells.groupby(["state", "district"]):
        used = [name for name, mask in district_masks(group, gefs.LATS, gefs.LONS).items() if mask[i, j]]
        if used:
            print(f"{district}, {state}: {', '.join(used)}")


if __name__ == "__main__":
    main()
