"""Compare IMD and IMERG for Kerala, June to September 2000-2009 only. Neither is "right".

An IMERG event uses its own mm limit per district, set so that both records have about
the same number of events (truth.matched_threshold). Here that limit comes from the whole
of 2000-2009, because this only describes the records. Models must set it again from each
split's training years.

    python scripts/compare_records.py        (run scripts/add_imerg.py first)
"""
from __future__ import annotations

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize

from kerala_rain.config import KERALA, SEASON_MONTHS, THRESHOLDS_MM
from kerala_rain.districts import study_districts
from kerala_rain.episodes import label_episodes
from kerala_rain.imerg import BOTH_FILE
from kerala_rain.observations import BOUNDARY_FILE, ROOT
from kerala_rain.splits import DEV_YEARS
from kerala_rain.truth import agreement, matched_threshold

AGREEMENT = ROOT / "reports" / "record_agreement.csv"
LARGEST = ROOT / "reports" / "record_disagreements.csv"
YEARLY = ROOT / "reports" / "record_yearly_extremes.csv"
MAP = ROOT / "reports" / "record_agreement.png"
LIMITS = THRESHOLDS_MM[:2]  # 204.5 mm is counts only
ROWS_SAVED = 20
RAMPS = {"overlap": ("#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"),
         "rank_correlation": ("#fde3d3", "#f9b48f", "#f47230", "#8a3508")}


def dev_kerala(both: pd.DataFrame) -> pd.DataFrame:
    """Kerala rows from the development years only, every month."""
    return both[(both["state"] == "Kerala") & both["imd_label"].dt.year.isin(DEV_YEARS)]


def compare_district(part: pd.DataFrame, limit_mm: float) -> dict:
    """Agreement for one district. Days missing in either record are dropped and counted."""
    ok = part.dropna(subset=["rain_max_mm", "imerg_max_mm"])
    imd, imerg = ok["rain_max_mm"].to_numpy(), ok["imerg_max_mm"].to_numpy()
    event = imd >= limit_mm
    limit = matched_threshold(imd, imerg, limit_mm)
    row = {"threshold_mm": limit_mm, "days": len(ok), "days_dropped": len(part) - len(ok),
           "imd_events": int(event.sum()),
           "imd_episodes": label_episodes(ok.loc[event, "imd_label"]).nunique(),
           "imerg_limit_mm": limit,
           "rank_correlation": ok["rain_max_mm"].corr(ok["imerg_max_mm"], method="spearman"),
           "mean_ratio_imerg_to_imd": ok["imerg_mean_mm"].mean() / ok["rain_mean_mm"].mean()}
    if np.isnan(limit):
        return row | {"note": "no IMD event" if not event.any() else "limit would be 0 mm or tied"}
    other = imerg >= limit
    a = agreement(event, other)
    # If the records were unrelated, this many days would still match by luck
    luck = event.sum() * other.sum() / len(ok)
    return row | {"imerg_events": int(other.sum()), "both": a["both"], "only_imd": a["only_a"], "only_imerg": a["only_b"],
                  "overlap": a["overlap"], "overlap_by_luck": luck / (event.sum() + other.sum() - luck), "note": ""}


def agreement_table(season: pd.DataFrame) -> pd.DataFrame:
    rows = [{"district": d, **compare_district(season[season["district"] == d], limit)}
            for limit in LIMITS for d in KERALA]
    return pd.DataFrame(rows)


def largest_disagreements(dev: pd.DataFrame, n: int) -> pd.DataFrame:
    """District-days with the biggest gap in mm, June-September, with IMERG one day either side."""
    dev = dev.sort_values(["district", "imd_label"])
    by = dev.groupby("district")
    t = dev.assign(imerg_day_before=by["imerg_max_mm"].shift(1), imerg_day_after=by["imerg_max_mm"].shift(-1),
                   imd_day_before=by["rain_max_mm"].shift(1), imd_day_after=by["rain_max_mm"].shift(-1),
                   imd_minus_imerg=dev["rain_max_mm"] - dev["imerg_max_mm"])
    t = t[t["imd_label"].dt.month.isin(SEASON_MONTHS)]
    t = t.reindex(t["imd_minus_imerg"].abs().sort_values(ascending=False).index).head(n)
    return t[["district", "imd_label", "rain_max_mm", "imerg_max_mm", "imd_minus_imerg", "rain_mean_mm", "imerg_mean_mm",
              "imd_day_before", "imd_day_after", "imerg_day_before", "imerg_day_after"]]


def yearly_extremes(dev: pd.DataFrame) -> pd.DataFrame:
    """Rank correlation of each year's wettest 1 and 7 days, using district means.

    This is the closest we can get to the published Kerala measure. Ten years is very few.
    """
    rows = []
    for district, part in dev.groupby("district"):
        s = part.set_index("imd_label")[["rain_mean_mm", "imerg_mean_mm"]].sort_index()
        row = {"district": district, "years": s.index.year.nunique()}
        for k in (1, 7):
            top = s.rolling(k).sum().groupby(s.index.year).max()
            row[f"wettest_{k}_day_rank_correlation"] = top["rain_mean_mm"].corr(top["imerg_mean_mm"], method="spearman")
        rows.append(row)
    return pd.DataFrame(rows)


def draw(table: pd.DataFrame) -> None:
    ink, muted = "#191919", "#666666"
    shapes = study_districts(gpd.read_file(BOUNDARY_FILE))
    main = table[table["threshold_mm"] == LIMITS[0]].set_index("district")
    shapes = shapes[shapes["ST_NM"] == "Kerala"].set_index("DISTRICT").join(main)
    panels = (("overlap", "Same event days", "Days both call an event / days either does"),
              ("rank_correlation", "Daily rain in the same order", "Spearman rank correlation, all days"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 8), layout="constrained")
    for ax, (column, title, label) in zip(axes, panels, strict=True):
        cmap = LinearSegmentedColormap.from_list(column, RAMPS[column])
        norm = Normalize(0, 1)
        shapes.plot(column=column, ax=ax, cmap=cmap, norm=norm, edgecolor="white", linewidth=1.5,
                    missing_kwds={"color": "#dddddd"})
        for name, row in shapes.iterrows():
            at = row.geometry.representative_point()
            value = row[column]
            # Names sit in the sea or beside the hills, so small districts stay readable
            west = name not in ("Idukki", "Wayanad", "Palakkad", "Pathanamthitta")
            ax.annotate(f"{name}  {value:.2f}" if np.isfinite(value) else f"{name}  no limit", (at.x, at.y),
                        xytext=(73.75 if west else 77.55, at.y), ha="left", va="center", fontsize=10, color=ink,
                        arrowprops={"arrowstyle": "-", "color": "#999999", "lw": 0.7})
        ax.set_xlim(73.7, 78.6)
        ax.set_title(title, loc="left", fontsize=12, color=ink)
        ax.set_axis_off()
        bar = fig.colorbar(plt.cm.ScalarMappable(norm, cmap), ax=ax, orientation="horizontal", shrink=0.7, pad=0.02)
        bar.set_label(label + " (1 = identical)", color=muted)
        bar.outline.set_visible(False)
        bar.ax.tick_params(colors=muted, length=0)
    fig.suptitle("How well IMD and IMERG agree, by Kerala district\nJune to September 2000-2009. Event: IMD district "
                 "maximum of at least 64.5 mm, and IMERG at its own matched limit", x=0.01, ha="left", fontsize=13, color=ink)
    fig.savefig(MAP, dpi=130)
    plt.close(fig)


def main() -> None:
    dev = dev_kerala(pd.read_parquet(BOTH_FILE))
    season = dev[dev["imd_label"].dt.month.isin(SEASON_MONTHS)]
    table = agreement_table(season)
    table.to_csv(AGREEMENT, index=False, float_format="%.4f")
    draw(table)
    print(f"{season['imd_label'].min():%Y-%m-%d} to {season['imd_label'].max():%Y-%m-%d}, {len(season)} district-days")
    for limit in LIMITS:
        t = table[table["threshold_mm"] == limit]
        print(f"\n{limit} mm" + (" (limited evidence)" if limit != LIMITS[0] else ""))
        print(t.drop(columns="threshold_mm").round(3).to_string(index=False))
        both, either = t["both"].sum(), t[["both", "only_imd", "only_imerg"]].sum().sum()
        print(f"All districts: {both:.0f} agreed of {either:.0f} event district-days, overlap {both / either:.3f}; "
              f"no fair IMERG limit: {t.loc[t['imerg_limit_mm'].isna(), 'district'].tolist() or 'none'}")

    big = largest_disagreements(dev, ROWS_SAVED)
    big.to_csv(LARGEST, index=False, float_format="%.2f")
    print(f"\nLargest disagreements in mm\n{big.head(8).to_string(index=False, float_format='%.1f')}")
    yearly = yearly_extremes(dev)
    yearly.to_csv(YEARLY, index=False, float_format="%.4f")
    print(f"\nYear-to-year extremes, 10 years only\n{yearly.round(2).to_string(index=False)}")
    print(yearly.filter(like="wettest").median().round(3).to_string())


if __name__ == "__main__":
    main()
