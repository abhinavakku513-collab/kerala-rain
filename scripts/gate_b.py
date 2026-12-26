"""Gate B: do the forecast files, places, units and dates line up? No model is trained.

    python scripts/gate_b.py        (run scripts/gefs_pilot.py first)

Uses July-August starts in 2005 and 2008 only, both development years.
"""
from __future__ import annotations

from datetime import date
from itertools import combinations

import eccodes as ec
import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from add_imerg import SHIFTS, shift_correlations
from gefs_pilot import PILOT_INITS, PILOT_LEADS, PILOT_YEARS
from matplotlib.colors import LinearSegmentedColormap, Normalize

from kerala_rain import gefs
from kerala_rain.config import SEASON_MONTHS, SEED, THRESHOLDS_MM
from kerala_rain.districts import cell_table, study_districts
from kerala_rain.episodes import count_events
from kerala_rain.gefs_index import MEMBERS, apcp_url
from kerala_rain.imerg import BOTH_FILE
from kerala_rain.metrics import brier, brier_skill
from kerala_rain.observations import (
    BOUNDARY_FILE,
    GRID_LATS,
    GRID_LONS,
    ROOT,
    district_daily,
    load_year,
)
from kerala_rain.truth import matched_threshold
from kerala_rain.windows import bucket_terms

REPORTS = ROOT / "reports"
DISTRICT_FILE = ROOT / "data" / "interim" / "gefs_pilot_district.parquet"
BUCKETS = gefs.buckets_for(PILOT_LEADS)
PAIRS = [((a, a + 3), (a, a + 6)) for a in (0, 24, 48)]  # 3-hour bucket inside a 6-hour one
MAIN_MM = THRESHOLDS_MM[0]
REFERENCE_YEARS = range(2000, 2005)  # before both pilot years
REPEATS = 2000
MAX_RATIO = 3
SHIFT_GROUPS = {"2005 and 2008": PILOT_YEARS, "2005": (2005,), "2008": (2008,)}
HAND_CHECK = date(2005, 7, 24)
RAMP = ("#eef5fd", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e")


# ---- buckets and members ----

def bucket_table(rain: np.ndarray, step: np.ndarray) -> pd.DataFrame:
    """6-hour minus 3-hour rain over every start, member and cell.

    Two buckets cannot be compared more finely than the coarser of their storage steps,
    so gaps smaller than that step are expected. A gap of a full step or more is a fault."""
    rows = []
    for three, six in PAIRS:
        i, j = BUCKETS.index(three), BUCKETS.index(six)
        gap = rain[:, :, j].astype(float) - rain[:, :, i]
        rows.append({"three_hour": f"{three[0]}-{three[1]}", "six_hour": f"{six[0]}-{six[1]}", "values": gap.size,
                     "below_zero": int((gap < 0).sum()), "lowest_mm": gap.min(),
                     "beyond_one_step": int((gap <= -np.maximum(step[:, :, i], step[:, :, j])[..., None, None] + 1e-4).sum()),
                     "largest_storage_step_mm": max(step[:, :, i].max(), step[:, :, j].max())})
    return pd.DataFrame(rows)


def member_table(rain: np.ndarray) -> pd.DataFrame:
    """How often two members hold exactly the same field, by bucket."""
    pairs = list(combinations(range(len(MEMBERS)), 2))
    rows = []
    for k, b in enumerate(BUCKETS):
        same = sum(int((rain[:, i, k] == rain[:, j, k]).all(axis=(1, 2)).sum()) for i, j in pairs)
        rows.append({"bucket": f"{b[0]}-{b[1]}", "pairs": len(pairs) * len(rain), "identical_pairs": same,
                     "mean_spread_mm": rain[:, :, k].std(axis=1, ddof=1).mean()})
    return pd.DataFrame(rows)


def grid_gap() -> float:
    """Largest gap in degrees between IMD points and the coordinates written in a real GEFS message."""
    init, member, bucket = PILOT_INITS[0], "c00", BUCKETS[-1]
    session = gefs.new_session()
    messages, _ = gefs.plan(session, init, member, PILOT_LEADS)
    raw = gefs.get_bytes(session, apcp_url(init, member), messages[bucket])
    handle = ec.codes_new_from_message(raw)
    lats, lons = (gefs.crop(ec.codes_get_array(handle, k).reshape(721, 1440)) for k in ("latitudes", "longitudes"))
    ec.codes_release(handle)
    imd = load_year(init.year)
    (south, north, west, east) = gefs.BOX
    imd = imd.sel(lat=slice(south, north), lon=slice(west, east))
    return float(max(np.abs(lats - imd["lat"].values[:, None]).max(), np.abs(lons - imd["lon"].values[None, :]).max()))


def hand_check(data: xr.Dataset, lat: float, lon: float, member: str, lead: int) -> pd.DataFrame:
    """One cell's six buckets, the signed sum by plain addition, and the total our code gives."""
    cell = data["rain_mm"].sel(lat=lat, lon=lon, member=member).values
    rows = [{"hours": f"{b[0]}-{b[1]}", "sign": sign, "mm": float(cell[BUCKETS.index(b)])} for sign, b in bucket_terms(lead)]
    total = sum(r["sign"] * r["mm"] for r in rows)
    stored = float(gefs.daily_rain(data, lead).sel(lat=lat, lon=lon, member=member))
    return pd.DataFrame([*rows, {"hours": "signed sum by hand", "mm": total}, {"hours": "gefs.daily_rain", "mm": stored}])


# ---- districts ----

def district_forecasts(files: list[xr.Dataset], cells: pd.DataFrame) -> pd.DataFrame:
    """One row per district, start date, lead and member, with the same cells and rule as IMD."""
    parts = []
    for lead in PILOT_LEADS:
        days = [gefs.daily_rain(f, lead) for f in files]
        inits = pd.DataFrame({"target_label": [d["target_label"].values for d in days],
                              "init_date": [d["init_date"].values for d in days]})
        stack = xr.concat([d.drop_vars(["init_date", "target_label"]) for d in days], dim="time")
        stack = stack.assign_coords(time=inits["target_label"].to_numpy())
        for member in MEMBERS:
            table = district_daily(stack.sel(member=member, drop=True), cells)
            parts.append(table.rename(columns={"imd_label": "target_label"}).assign(lead=lead, member=member)
                         .merge(inits, on="target_label", validate="many_to_one"))
    return pd.concat(parts, ignore_index=True)


def shift_table(forecast: pd.DataFrame, both: pd.DataFrame, groups: dict[str, tuple[int, ...]]) -> pd.DataFrame:
    """Area-average ensemble mean against each record, on the matching label and 2 days either side.

    `groups` names the sets of years. The first row is the test that counts. The others are context:
    a date fault would move every area and both records in the same way.
    """
    rows = {}
    for area, states in (("Kerala", ["Kerala"]), ("33 districts", list(both["state"].unique()))):
        seen = both[both["state"].isin(states)].groupby("imd_label")[["rain_mean_mm", "imerg_mean_mm"]].mean()
        for record, column in (("IMD", "rain_mean_mm"), ("IMERG", "imerg_mean_mm")):
            for lead, part in forecast[forecast["state"].isin(states)].groupby("lead"):
                series = part.groupby("target_label")["rain_mean_mm"].mean()
                for name, years in groups.items():
                    days = series.index[series.index.year.isin(years)]
                    rows[f"{area}, {record}, lead {lead}, {name}"] = shift_correlations(series, seen[column], days)
    table = pd.DataFrame(rows).T
    table["highest_shift"] = table[list(SHIFTS)].idxmax(axis=1)
    return table.rename_axis("series")


def amount_table(forecast: pd.DataFrame, observed: pd.Series) -> pd.DataFrame:
    """Kerala-average rain per day, forecast and IMD, over the same labels."""
    rows = []
    for (lead, year), part in forecast.groupby(["lead", forecast["target_label"].dt.year]):
        series = part.groupby("target_label")["rain_mean_mm"].mean()
        seen = observed.reindex(series.index)
        rows.append({"lead": lead, "year": year, "days": len(series), "forecast_mm": series.mean(),
                     "imd_mm": seen.mean(), "forecast_over_imd": series.mean() / seen.mean()})
    return pd.DataFrame(rows)


# ---- extra members ----

def chances(forecast: pd.DataFrame, limit_mm: float) -> pd.DataFrame:
    """Share of members at or above the limit, on rain days that BOTH leads cover."""
    hit = forecast.assign(hit=forecast["rain_max_mm"] >= limit_mm)
    share = hit.pivot(index=["district", "target_label"], columns=["lead", "member"], values="hit")
    share = share[[2, 3]].dropna().astype(float)
    return pd.DataFrame({"lead 2 (5 members)": share[2].mean(axis=1), "lead 3 (5 members)": share[3].mean(axis=1),
                         "leads 2 and 3 (10 members)": share.mean(axis=1)}).reset_index()


def weekly_interval(difference: pd.Series, days: pd.Series) -> tuple[float, float]:
    """95% interval of the mean, resampling whole weeks with all districts together."""
    iso = days.dt.isocalendar()
    by_week = difference.groupby([iso["year"], iso["week"]]).agg(["sum", "count"]).to_numpy()
    pick = np.random.default_rng(SEED).integers(0, len(by_week), (REPEATS, len(by_week)))
    total = by_week[pick].sum(axis=1)
    low, high = np.percentile(total[:, 0] / total[:, 1], [2.5, 97.5])
    return float(low), float(high)


def reference(both: pd.DataFrame) -> pd.DataFrame:
    """From 2000-2004 only: each district's July-August event rate, and its matched IMERG limit."""
    past = both[both["imd_label"].dt.year.isin(REFERENCE_YEARS)]
    season = past[past["imd_label"].dt.month.isin(SEASON_MONTHS)]
    limit = {d: matched_threshold(p["rain_max_mm"], p["imerg_max_mm"], MAIN_MM) for d, p in season.groupby("district")}
    out = pd.DataFrame({"imerg_limit_mm": limit}).rename_axis("district").reset_index()
    summer = past[past["imd_label"].dt.month.isin((7, 8))].merge(out, on="district")
    for name, event in (("IMD", summer["rain_max_mm"] >= MAIN_MM),
                        ("IMERG", summer["imerg_max_mm"] >= summer["imerg_limit_mm"])):
        out[f"{name}_rate"] = out["district"].map(event.groupby(summer["district"]).mean())
    return out


def extra_member_table(chance: pd.DataFrame, both: pd.DataFrame) -> pd.DataFrame:
    """Brier scores against each record separately, and the paired difference from lead 2 alone."""
    options = [c for c in chance.columns if "member" in c]
    data = chance.merge(both, left_on=["district", "target_label"], right_on=["district", "imd_label"],
                        validate="one_to_one").merge(reference(both), on="district")
    if len(data) != len(chance):
        raise ValueError("some forecast rain days have no observation")
    rows = []
    for record, column, limit in (("IMD", "rain_max_mm", pd.Series(MAIN_MM, data.index)),
                                  ("IMERG", "imerg_max_mm", data["imerg_limit_mm"])):
        keep = data[limit.notna() & data[column].notna()]
        event = (keep[column] >= limit[keep.index]).astype(float)
        for name, years in (("both years", PILOT_YEARS), ("2005", (2005,)), ("2008", (2008,))):
            part = keep[keep["target_label"].dt.year.isin(years)]
            y = event[part.index]
            episodes = count_events(pd.DataFrame({"rain_max_mm": y, "imd_label": part["target_label"]}), 1, 2)["episodes"]
            base = (part[options[0]] - y) ** 2
            for option in options:
                low, high = weekly_interval((part[option] - y) ** 2 - base, part["target_label"])
                rows.append({"record": record, "years": name, "option": option, "district_days": len(part),
                             "events": int(y.sum()), "episodes": episodes, "brier": brier(part[option], y),
                             "skill_vs_climatology": brier_skill(part[option], y, part[f"{record}_rate"]),
                             "minus_lead2": brier(part[option], y) - base.mean(), "low": low, "high": high,
                             "events_given_no_chance": int((part[option][y == 1] == 0).sum())})
    return pd.DataFrame(rows)


# ---- map ----

def draw(files: list[xr.Dataset], observed: pd.Series, shapes: gpd.GeoDataFrame) -> pd.Timestamp:
    """The wettest pilot day by Kerala-average IMD rain: lead 1 ensemble mean beside IMD."""
    by_label = {gefs.daily_rain(f, 1)["target_label"].values: f for f in files}
    day = pd.Timestamp(observed.reindex(pd.DatetimeIndex(list(by_label))).idxmax())
    forecast = gefs.daily_rain(by_label[day.to_datetime64()], 1).mean("member")
    imd = load_year(day.year).sel(time=day, lat=forecast["lat"], lon=forecast["lon"])
    ink, muted = "#191919", "#666666"
    norm, cmap = Normalize(0, 150), LinearSegmentedColormap.from_list("rain", RAMP)
    cmap.set_bad("#ffffff")
    outline = shapes.dissolve("ST_NM").boundary
    fig, axes = plt.subplots(1, 2, figsize=(11, 8.6), layout="constrained", sharey=True)
    for ax, field, title in ((axes[0], forecast, "GEFS forecast, lead 1, mean of 5 members"),
                             (axes[1], imd, "IMD gridded gauges (land only)")):
        image = ax.pcolormesh(field["lon"], field["lat"], np.ma.masked_invalid(field.values), cmap=cmap, norm=norm)
        outline.plot(ax=ax, color=ink, linewidth=.9)
        ax.set_title(title, loc="left", fontsize=12, color=ink)
        ax.set_xlabel("Longitude, degrees east", color=muted)
        ax.set_aspect("equal")
        ax.set_xlim(71, 79)
        ax.set_ylim(7, 20)
        ax.tick_params(colors=muted)
        for name, lat, lon in (("Goa", 15.3, 74.0), ("Kochi", 9.97, 76.27)):
            ax.annotate(name, (lon, lat), xytext=(lon - 1.6, lat), color=ink, fontsize=10, va="center",
                        arrowprops={"arrowstyle": "-", "color": ink, "lw": .7})
    axes[0].set_ylabel("Latitude, degrees north", color=muted)
    bar = fig.colorbar(image, ax=axes, orientation="horizontal", shrink=.6, extend="max")
    bar.set_label("Rain in 24 hours, mm", color=muted)
    bar.outline.set_visible(False)
    fig.suptitle(f"24 hours to 08:30 IST on {day:%d %B %Y}. Outlines: states, study districts only",
                 x=.01, ha="left", fontsize=13, color=ink)
    fig.savefig(REPORTS / "gate_b_map.png", dpi=130)
    plt.close(fig)
    return day


def show(title: str, table: pd.DataFrame, name: str, digits: int = 3) -> None:
    table.to_csv(REPORTS / name, index=table.index.name is not None, float_format="%.5f")
    print(f"\n{title}  [{name}]\n{table.round(digits).to_string()}")


def main() -> None:
    bad = {i: p for i in PILOT_INITS if (p := gefs.problem_with(i, PILOT_LEADS))}
    if bad:
        raise SystemExit(f"{len(bad)} pilot dates are not usable: {bad}")
    files = [gefs.load_date(i, PILOT_LEADS) for i in PILOT_INITS]
    rain, step = (np.stack([f[k].values for f in files]) for k in ("rain_mm", "step_mm"))
    shapes = study_districts(gpd.read_file(BOUNDARY_FILE))
    cells = cell_table(shapes, GRID_LATS, GRID_LONS)
    both = pd.read_parquet(BOTH_FILE)
    both = both[both["imd_label"].dt.year < 2010]
    table = district_forecasts(files, cells)
    table.to_parquet(DISTRICT_FILE, index=False)
    kerala = table[table["state"] == "Kerala"]
    observed = both[both["state"] == "Kerala"].groupby("imd_label")["rain_mean_mm"].mean()

    buckets, members = bucket_table(rain, step), member_table(rain)
    show("Bucket test", buckets, "gate_b_buckets.csv")
    show("Members", members, "gate_b_members.csv")
    gap = grid_gap()
    print(f"\nLargest grid gap against IMD: {gap:.2e} degrees")
    example = files[PILOT_INITS.index(HAND_CHECK)]
    show(f"Hand check: 10.25N 76.5E, start {HAND_CHECK}, p01, lead 2", hand_check(example, 10.25, 76.5, "p01", 2),
         "gate_b_hand_check.csv", 2)
    shifts, amounts = shift_table(table, both, SHIFT_GROUPS), amount_table(kerala, observed)
    show("Shift test", shifts, "gefs_shift_test.csv")
    show("Kerala average rain, mm per day", amounts, "gate_b_amounts.csv", 2)
    state = both[both["state"] == "Kerala"]
    show("Extra members, 64.5 mm", extra_member_table(chances(kerala, MAIN_MM), state), "gefs_extra_members.csv", 4)
    show("Reference from 2000-2004", reference(state), "gefs_pilot_reference.csv")
    print(f"\nMap day: {draw(files, observed, shapes):%Y-%m-%d}")

    checks = {"buckets": bool((buckets["beyond_one_step"] == 0).all()), "grid": gap < gefs.MATCH,
              "shift 0 wins, lead 1": shifts.loc["Kerala, IMD, lead 1, 2005 and 2008", "highest_shift"] == 0,
              f"amounts within {MAX_RATIO} times": bool(amounts["forecast_over_imd"].between(1 / MAX_RATIO, MAX_RATIO).all()),
              "members differ after hour 3": bool((members.loc[members["bucket"] != "0-3", "identical_pairs"] == 0).all())}
    print("\n" + "\n".join(f"{'PASS' if ok else 'FAIL'}  {name}" for name, ok in checks.items()))
    print("Look at reports/gate_b_map.png by eye before calling Gate B passed.")
    if not all(checks.values()):
        raise SystemExit("Gate B: FAIL")


if __name__ == "__main__":
    main()
