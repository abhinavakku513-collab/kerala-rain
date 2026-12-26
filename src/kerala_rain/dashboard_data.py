"""Read the saved final results for the dashboard. Nothing here fits, tunes or saves anything.

Predictions come from reports/final/predictions.parquet and scores from the CSV files beside it.
"""
from __future__ import annotations

from datetime import date, timedelta, timezone
from pathlib import Path

import pandas as pd

from .districts import study_districts
from .windows import imerg_window

ROOT = Path(__file__).resolve().parents[2]
FINAL = ROOT / "reports" / "final"
BOUNDARIES = ROOT / "data" / "raw" / "boundaries" / "2011_Dist.shp"  # same file as observations.BOUNDARY_FILE, without needing imdlib

MODEL, LIMIT_MM, MAIN_TARGET = "with moisture and wind", 64.5, 0.10
RECORDS = ("IMD", "IMERG")
IST = timezone(timedelta(hours=5, minutes=30), "IST")
COLUMNS = ["init_date", "target_label", "district", "evaluate", "chance", "alert", "imd_max_mm", "imerg_max_mm", "imd", "imerg"]
BOTH, IMD_ONLY, IMERG_ONLY, NEITHER, UNKNOWN = "Both", "IMD only", "IMERG only", "Neither", "Not comparable"
VERDICTS = {"at or below target": "met", "above target, but not clearly": "above target, not clearly", "clearly above target": "clearly missed"}
FEW_EPISODES = 10


def load_predictions(folder: Path = FINAL) -> pd.DataFrame:
    """The main model's saved chances for 2010-2019: one row per district and rain day."""
    keep = [("role", "==", "evaluate"), ("threshold_mm", "==", LIMIT_MM), ("model", "==", MODEL)]
    rows = pd.read_parquet(folder / "predictions.parquet", columns=COLUMNS, filters=keep)
    if rows.empty or rows.duplicated(["target_label", "district"]).any():
        raise ValueError("the saved predictions are empty or list a district twice on one day")
    return rows.assign(records=[seen_by(a, b) for a, b in zip(rows["imd"], rows["imerg"], strict=True)])


def load_table(name: str, folder: Path = FINAL) -> pd.DataFrame:
    return pd.read_csv(folder / f"{name}.csv")


def seen_by(imd: float, imerg: float) -> str:
    """Which record had heavy rain. A missing value is never read as "no rain"."""
    if pd.isna(imd) or pd.isna(imerg):
        return UNKNOWN
    return {(1, 1): BOTH, (1, 0): IMD_ONLY, (0, 1): IMERG_ONLY, (0, 0): NEITHER}[int(imd), int(imerg)]


def day_rows(rows: pd.DataFrame, day: date) -> pd.DataFrame:
    """The 14 districts on one rain day, highest chance first. Empty when nothing was saved for that day."""
    return rows[rows["target_label"] == pd.Timestamp(day)].sort_values("chance", ascending=False, ignore_index=True)


def busiest_day(rows: pd.DataFrame, year: int, month: int) -> date:
    """The day of a month with heavy rain in the most districts: by IMD, then by IMERG."""
    when = rows["target_label"].dt
    part = rows[(when.year == year) & (when.month == month)]
    return part.groupby("target_label")[["imd", "imerg"]].sum().sort_values(["imd", "imerg"]).index[-1].date()


def times_ist(one: pd.Series) -> dict[str, str]:
    """Forecast start and rain window in Indian time."""
    start, end = imerg_window(one["target_label"].date())
    begun = one["init_date"].tz_localize("UTC")
    return {k: f"{t.astimezone(IST):%d %b %Y, %H:%M} IST" for k, t in {"forecast": begun, "start": start, "end": end}.items()}


def alert_level(levels: pd.DataFrame, year: int, target: float = MAIN_TARGET) -> float:
    pick = levels[(levels["threshold_mm"] == LIMIT_MM) & (levels["model"] == MODEL) & (levels["weights"] == "equal") & (levels["evaluate"] == year)]
    return float(pick.loc[(pick["target"] - target).abs() < 1e-9, "alert_level"].item())


def target_scores(targets: pd.DataFrame, scope: str) -> pd.DataFrame:
    """One row per target and record for the main model, equal weights."""
    pick = (targets["threshold_mm"] == LIMIT_MM) & (targets["model"] == MODEL) & (targets["weights"] == "equal") & (targets["scope"] == scope)
    out = targets[pick].sort_values(["target", "record"], ignore_index=True)
    return out.assign(verdict=[verdict(r) for r in out.to_dict("records")], missed=(out["miss_rate"] * out["events"]).round())


def verdict(row: dict) -> str:
    if isinstance(row["note"], str):
        return row["note"]
    if row["episodes"] < FEW_EPISODES:
        return "too few episodes to judge"
    return VERDICTS[row["miss_rate_by_episode_result"]]


def wider_rows(scores: pd.DataFrame, scope: str, column: str) -> pd.DataFrame:
    """Each model's row from the block length (1 or 2 weeks) that gives the wider interval for `column`."""
    part = scores[(scores["threshold_mm"] == LIMIT_MM) & (scores["scope"] == scope)]
    width = part[f"{column}_high"] - part[f"{column}_low"]
    return part.loc[width.groupby([part["record"], part["model"]]).idxmax()].reset_index(drop=True)


def kerala_outlines(path: Path = BOUNDARIES) -> dict[str, dict]:
    """District -> outline (lon and lat lists, None between separate parts) and a point inside it for the label."""
    import geopandas as gpd

    shapes = study_districts(gpd.read_file(path))
    out = {}
    for name, shape in shapes[shapes["ST_NM"] == "Kerala"].set_index("DISTRICT").geometry.simplify(0.004).items():
        lon, lat = [], []
        for part in getattr(shape, "geoms", [shape]):
            xs, ys = part.exterior.xy
            lon += [*xs, None]
            lat += [*ys, None]
        inside = shape.representative_point()
        out[name] = {"lon": lon, "lat": lat, "x": inside.x, "y": inside.y}
    return out
