"""Why did 2022 match IMD better one day early? A look after the 2021-2025 test. It changes no result, moves no date and works out no score.

    python scripts/explain_shift_2022.py

Shift -1 means: the forecast for rain day D looks more like the rain recorded on day D-1, so the forecast ran late.
A date fault would show in every area, against both records and at both leads. Writes reports/extra_test_shift_2022.csv (rows with a month are for that month alone).
"""
from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

from kerala_rain.districts import cell_table, study_districts
from kerala_rain.frozen_test import NEW_YEARS, SHIFTS, observed_daily
from kerala_rain.gefs import load_year_file, season_year
from kerala_rain.gefs_operational import LEADS, OPERATIONAL_DIR
from kerala_rain.imerg import BOTH_FILE
from kerala_rain.observations import (
    BOUNDARY_FILE,
    GRID_LATS,
    GRID_LONS,
    ROOT,
    district_daily,
)
from kerala_rain.scoring import block_numbers, interval, week_draws

OUT = ROOT / "reports" / "extra_test_shift_2022.csv"
OBSERVED = {"IMD": "rain_mean_mm", "IMERG": "imerg_mean_mm"}
YEAR = 2022


def forecast_rain(season: xr.Dataset, cells: pd.DataFrame) -> pd.DataFrame:
    """Member-average rain, averaged over each district's cells, as in the test's date check. (`fc2_mean_mm` is another thing: the wettest cell.)"""
    leads = [district_daily(season["rain_mm"].sel(lead=k, drop=True).mean("member", skipna=False).rename(target_label="time"), cells).set_index(["state", "district", "imd_label"])["rain_mean_mm"].rename(f"fc{k}") for k in LEADS]
    return pd.concat(leads, axis=1).rename_axis(["state", "district", "target_label"]).reset_index()


def one_year(year: int, cells: pd.DataFrame) -> pd.DataFrame:
    return forecast_rain(season_year(year, LEADS, OPERATIONAL_DIR) if year in NEW_YEARS else load_year_file(year), cells)


def daily_mean(rows: pd.DataFrame, day: str, column: str) -> pd.Series:
    """Plain average over districts for each day. A day with a missing district is missing."""
    return rows.groupby(day)[column].agg(lambda v: v.mean(skipna=False)).sort_index()


def pairs(a: pd.Series, b: pd.Series, shift: int) -> pd.DataFrame:
    """`a` on day D beside `b` on day D + shift."""
    return pd.DataFrame({"a": a, "b": b.reindex(a.index + pd.Timedelta(days=shift)).to_numpy()}).dropna()


def shifts(a: pd.Series, b: pd.Series) -> dict:
    out = {f"shift {s:+d}" if s else "shift 0": pairs(a, b, s).corr().iloc[0, 1] for s in SHIFTS}
    return out | {"days": len(pairs(a, b, 0)), "highest": max(out, key=out.get)}


def early_minus_same(a: pd.Series, b: pd.Series) -> dict:
    """Correlation at shift -1 minus shift 0, with 95% intervals from drawing whole weeks again."""
    both = pd.DataFrame({"a": a, "same": pairs(a, b, 0)["b"], "early": pairs(a, b, -1)["b"]}).dropna()

    def gap(d: np.ndarray) -> float:
        c = np.corrcoef(d, rowvar=False)
        return c[0, 2] - c[0, 1]
    data = both.to_numpy()
    out = {"early_minus_same": gap(data)}
    for weeks in (1, 2):
        block = block_numbers(both.index.to_series(), weeks)
        groups = [np.flatnonzero(block == b) for b in range(block.max() + 1)]
        values = np.array([gap(data[np.concatenate([np.tile(groups[b], n) for b, n in enumerate(draw) if n])]) for draw in week_draws(len(groups))])
        out[f"low_{weeks}w"], out[f"high_{weeks}w"] = interval(values)
    return out


def series(forecast: pd.DataFrame, daily: pd.DataFrame, years: list[int]) -> Iterator[dict]:
    """One line per area, year, lead and record, plus IMERG against IMD."""
    for area in ("Kerala", "all 33 districts", "outside Kerala"):
        def inside(d: pd.DataFrame, area: str = area) -> pd.DataFrame:
            return d if area == "all 33 districts" else d[(d["state"] == "Kerala") == (area == "Kerala")]
        seen = {r: daily_mean(inside(daily), "imd_label", c) for r, c in OBSERVED.items()}
        for lead in LEADS:
            made = daily_mean(inside(forecast), "target_label", f"fc{lead}")
            for year in years:
                for record, rain in seen.items():
                    yield {"compared": f"forecast, lead {lead}", "area": area, "year": year, "record": record, **shifts(made[made.index.year == year].dropna(), rain)}
        for year in years:
            yield {"compared": "IMERG", "area": area, "year": year, "record": "IMD", **shifts(seen["IMERG"][seen["IMERG"].index.year == year].dropna(), seen["IMD"])}


def main() -> None:
    cells = cell_table(study_districts(gpd.read_file(BOUNDARY_FILE)), GRID_LATS, GRID_LONS)
    years = [*range(2000, 2020), *NEW_YEARS]
    with ProcessPoolExecutor(4) as pool:
        made = dict(zip(years, pool.map(partial(one_year, cells=cells), years), strict=True))
    new, old = (pd.concat([made[y] for y in years if (y in NEW_YEARS) == late], ignore_index=True) for late in (True, False))
    seen = observed_daily(NEW_YEARS, cells, opened=True)  # the test has been run, so forecasts and rain may meet
    past = pd.read_parquet(BOTH_FILE)
    table = pd.DataFrame([*series(new, seen, list(NEW_YEARS)), *series(old, past, list(range(2000, 2020)))])

    show = table[table["year"].isin(NEW_YEARS)]
    print(show[(show["year"] == YEAR)].drop(columns="days").round(3).to_string(index=False))
    test = pd.read_csv(ROOT / "reports" / "final_2021_2025" / "date_check.csv").iloc[1:]
    mine = show.query("area == 'Kerala' and record == 'IMD' and compared == 'forecast, lead 2'")
    print("\nlargest gap to the test's own date check:", np.abs(test.filter(like="shift ").iloc[:, :5].to_numpy(float) - mine.filter(like="shift ").to_numpy(float)).max())
    print("\nHow often each shift is highest, Kerala, IMD, by year 2000-2025:")
    print(table[(table["area"] == "Kerala") & (table["record"] == "IMD")].groupby(["compared", "highest"])["year"].agg(["count", lambda v: ", ".join(map(str, v)) if len(v) < 8 else "..."]).to_string())
    print("\nThe other new years, Kerala, lead 2 and 3:")
    print(show[(show["area"] == "Kerala") & (show["compared"] != "IMERG")].drop(columns=["area", "days"]).round(3).to_string(index=False))

    kerala, wet = new[new["state"] == "Kerala"], seen[seen["state"] == "Kerala"]
    a = daily_mean(kerala, "target_label", "fc2")
    a = a[a.index.year == YEAR]
    for record, column in OBSERVED.items():
        print(f"\n2022, Kerala, lead 2, {record}: shift -1 minus shift 0:", {k: round(float(v), 3) for k, v in early_minus_same(a, daily_mean(wet, "imd_label", column)).items()})
    b = daily_mean(wet, "imd_label", "rain_mean_mm")
    rain = {r: daily_mean(wet, "imd_label", c) for r, c in OBSERVED.items()}
    satellite = rain["IMERG"][rain["IMERG"].index.year == YEAR]
    months = pd.DataFrame([{"compared": name, "area": "Kerala", "year": YEAR, "month": m, "record": r, **shifts(one[one.index.month == m].dropna(), rain[r])}
                           for name, one, r in (("forecast, lead 2", a, "IMD"), ("forecast, lead 2", a, "IMERG"), ("IMERG", satellite, "IMD")) for m in (6, 7, 8, 9)])
    pd.concat([table, months]).to_csv(OUT, index=False, float_format="%.6f")
    print("\n2022 by month, Kerala:\n" + months.drop(columns=["area", "year"]).round(3).to_string(index=False))
    print("\nIMERG against IMD, Kerala, new years:\n" + show[(show["area"] == "Kerala") & (show["compared"] == "IMERG")].drop(columns=["area", "days"]).round(3).to_string(index=False))
    d = daily_mean(kerala, "target_label", "fc3")
    print("\nTwo forecasts for the same rain day from different start dates (lead 2 against lead 3), Kerala 2022:", shifts(a, d[d.index.year == YEAR]))
    counts = []
    for (state, district), g in new[new["target_label"].dt.year == YEAR].groupby(["state", "district"]):
        rain = seen[(seen["state"] == state) & (seen["district"] == district)].set_index("imd_label")
        counts += [{"in_kerala": state == "Kerala", "record": r, "highest": shifts(g.set_index("target_label")["fc2"], rain[c])["highest"]} for r, c in OBSERVED.items()]
    print("\nDistricts by their highest shift, 2022, lead 2:\n" + pd.DataFrame(counts).value_counts().unstack(fill_value=0).to_string())
    print("\nIMD rain against its own previous day, Kerala:", {y: round(float(pairs(b[(b.index.year == y) & b.index.month.isin((6, 7, 8, 9))], b, -1).corr().iloc[0, 1]), 3) for y in NEW_YEARS})
    z = pairs(a, b, 0)
    out = {d: pairs(a.drop(d), b, -1).corr().iloc[0, 1] - pairs(a.drop(d), b, 0).corr().iloc[0, 1] for d in z.index}
    print("\nShift -1 minus shift 0 when one day is left out: the 5 lowest", {f"{k:%d %b}": round(float(v), 3) for k, v in pd.Series(out).nsmallest(5).items()})


if __name__ == "__main__":
    main()
