"""Score the saved baseline predictions for 2006-2009 and draw the charts. Fits nothing.

    python scripts/score_baselines.py      (run run_baselines.py first)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from run_baselines import PREDICTIONS
from sklearn.metrics import precision_recall_curve

from kerala_rain.baselines import (
    CLIMATOLOGY,
    CORRECTED,
    CSGD,
    FULL_LOGISTIC,
    LIGHTGBM,
    MODELS,
    RAW,
    load_development_rows,
)
from kerala_rain.config import THRESHOLDS_MM
from kerala_rain.episodes import label_episodes
from kerala_rain.metrics import relative_value, reliability
from kerala_rain.observations import ROOT
from kerala_rain.scoring import (
    Scope,
    add_alerts,
    add_events,
    misses_by_agreement,
    record_views,
    score_all,
)
from kerala_rain.splits import development_splits

REPORTS = ROOT / "reports"
NOTE = {64.5: "main", 115.6: "limited evidence"}
YEARS = tuple(s.evaluate for s in development_splits())
WETTEST = 2007
SCOPES: list[Scope] = [("2006-2009", lambda r: r["evaluate"] > 0), *((str(y), lambda r, y=y: r["evaluate"] == y) for y in YEARS),
                       (f"without {WETTEST}", lambda r: r["evaluate"] != WETTEST)]
COST_LOSS = (0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)
WEAK_BIN = 20
EDGES = [0, .02, .05, .1, .2, .3, .5, .7]  # lower edges of the bins in metrics.reliability
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
STYLE = {CLIMATOLOGY: ("#666666", ":"), RAW: ("#f2a600", "--"), CORRECTED: ("#257de0", "-"), CSGD: ("#f47230", "-."), LIGHTGBM: ("#00b894", "-"),
         FULL_LOGISTIC: ("#8e44ad", "--")}
RECORD_STYLE = {"IMD": ("#257de0", "o"), "IMERG": ("#f47230", "s")}


def counts_204(table: pd.DataFrame, years: tuple[int, ...] = YEARS) -> pd.DataFrame:
    """204.5 mm: events and episodes only, no model."""
    mm = THRESHOLDS_MM[2]
    rows = []
    for name, part in [*((str(y), table[table["year"] == y]) for y in years), (f"{years[0]}-{years[-1]}", table[table["year"].isin(years)])]:
        dates = part.loc[part["imd_max_mm"] >= mm, "target_label"]
        rows.append({"threshold_mm": mm, "scope": name, "record": "IMD", "district_days": len(part), "events": len(dates),
                     "episodes": label_episodes(dates).nunique()})
    return pd.DataFrame(rows)


def by_view(rows: pd.DataFrame, limit: float, models: tuple[str, ...] = MODELS):
    for name, column, view in record_views(rows[rows["threshold_mm"] == limit]):
        if name in RECORD_STYLE:
            for model in models:
                one = view[view["model"] == model]
                yield name, model, one["chance"].to_numpy(), one[column].to_numpy()


def reliability_table(rows: pd.DataFrame, models: tuple[str, ...] = MODELS) -> pd.DataFrame:
    out = pd.DataFrame([{"threshold_mm": mm, "record": record, "model": model, **bin_} for mm in NOTE
                        for record, model, p, y in by_view(rows, mm, models) for bin_ in reliability(p, y)])
    return out.assign(weak_evidence=out["count"] < WEAK_BIN)


def value_table(rows: pd.DataFrame, models: tuple[str, ...] = MODELS) -> pd.DataFrame:
    """Someone with cost-loss ratio C acts when the chance is at least C, which is best if chances are honest."""
    return pd.DataFrame([{"threshold_mm": mm, "record": record, "model": model, "cost_loss": c, "relative_value": relative_value(p >= c, y, c)}
                         for mm in NOTE for record, model, p, y in by_view(rows, mm, models) for c in COST_LOSS])


def tidy(ax) -> None:
    ax.grid(color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)


def save(fig, name: str, folder: Path = REPORTS) -> None:
    fig.savefig(folder / name, dpi=150, facecolor="white")
    plt.close(fig)


def draw_reliability(bins: pd.DataFrame, limit: float, models: tuple[str, ...] = MODELS, prefix: str = "baseline",
                     period: str = "2006-2009", folder: Path = REPORTS) -> None:
    fig, axes = plt.subplots(2, len(models), figsize=(3.2 * len(models), 6.4), height_ratios=[3, 1.3], sharex="row", sharey="row", layout="constrained")
    rows = bins[bins["threshold_mm"] == limit]
    for k, model in enumerate(models):
        top, low = axes[0, k], axes[1, k]
        top.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":", label="Perfect" if k == 0 else None)
        for record, (color, marker) in RECORD_STYLE.items():
            one = rows[(rows["model"] == model) & (rows["record"] == record)]
            top.plot(one["mean_forecast"], one["observed"], color=color, lw=1.6, zorder=2)
            for weak, face in ((False, color), (True, "white")):
                part = one[one["weak_evidence"] == weak]
                label = f"{record}{', fewer than 20 cases' if weak else ''}" if k == 0 else None
                top.scatter(part["mean_forecast"], part["observed"], s=44, marker=marker, facecolor=face, edgecolor=color, lw=1.6, zorder=3, label=label)
        counted = rows[(rows["model"] == model) & (rows["record"] == "IMD")]
        place = [EDGES.index(v) for v in counted["low"]]
        bars = low.bar(place, counted["count"], 0.8, color="#b9b9b9")
        low.bar_label(bars, fontsize=7.5, color=INK, padding=1)
        low.set_xticks(range(len(EDGES)), labels=[f"{100 * v:g}%" for v in EDGES])
        low.set(ylim=(0.7, 3e4), xlim=(-0.6, len(EDGES) - 0.4))
        low.set_yscale("log")
        top.set_title(model[0].upper() + model[1:], fontsize=10, color=INK)
        top.set_xlabel("Forecast chance", fontsize=9, color=INK)
        low.set_xlabel("Bin, by its lowest chance", fontsize=9, color=INK)
        tidy(top)
        tidy(low)
    axes[0, 0].set_ylabel("How often it happened", fontsize=9, color=INK)
    axes[1, 0].set_ylabel("District-days, IMD (log)", fontsize=9, color=INK)
    fig.legend(loc="outside lower center", ncols=5, fontsize=9, frameon=False)
    line = " " if len(models) > 3 else "\n"  # the title is wider than three panels
    fig.suptitle(f"Does a forecast chance match how often it happened?{line}At least {limit} mm ({NOTE[limit]}), Kerala, June-September {period}",
                 fontsize=12, color=INK)
    save(fig, f"{prefix}_reliability_{int(limit)}.png", folder)


def draw_curves(rows: pd.DataFrame, values: pd.DataFrame, limit: float, models: tuple[str, ...] = MODELS, prefix: str = "baseline",
                what: str = "Baselines", period: str = "2006-2009", folder: Path = REPORTS) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), sharey="row", layout="constrained")
    for record, model, p, y in by_view(rows, limit, models):
        k = list(RECORD_STYLE).index(record)
        color, dash = STYLE[model]
        precision, recall, _ = precision_recall_curve(y, p)
        axes[0, k].plot(recall[:-1], precision[:-1], color=color, ls=dash, lw=2, drawstyle="steps-post", label=model if k == 0 else None)
        one = values[(values["threshold_mm"] == limit) & (values["record"] == record) & (values["model"] == model)]
        axes[1, k].plot(one["cost_loss"], one["relative_value"], color=color, ls=dash, lw=2)
        if model == models[0]:
            axes[0, k].axhline(y.mean(), color=INK, lw=0.8)
            axes[0, k].set_title(f"Against {record}: {int(y.sum())} events, event rate {y.mean():.3f} (black line)", fontsize=10, color=INK)
    for k in range(2):
        axes[0, k].set(xlabel="Share of events caught (recall)", xlim=(0, 1), ylim=(0, 1))
        axes[1, k].set(xlabel="Cost-loss ratio (log scale, not a real Kerala cost)", xscale="log", ylim=(-0.5, 1))
        axes[1, k].set_xticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5], labels=["0.01", "0.02", "0.05", "0.1", "0.2", "0.5"])
        axes[1, k].minorticks_off()
        axes[1, k].axhline(0, color=INK, lw=0.8)
        tidy(axes[0, k])
        tidy(axes[1, k])
    axes[0, 0].set_ylabel("Share of alerts that were right (precision)", fontsize=9, color=INK)
    axes[1, 0].set_ylabel("Relative value (1 = perfect, 0 = no help)", fontsize=9, color=INK)
    fig.legend(loc="outside lower center", ncols=5, fontsize=9, frameon=False)
    fig.suptitle(f"{what} at {limit} mm ({NOTE[limit]}), Kerala, June-September {period}", fontsize=12, color=INK)
    save(fig, f"{prefix}_curves_{int(limit)}.png", folder)


def show(scores: pd.DataFrame, pairs: pd.DataFrame) -> None:
    def ci(r, name):
        return f"{r[name]:.3f} [{r[name + '_low']:.3f}, {r[name + '_high']:.3f}]"
    for (mm, record), group in scores[scores["scope"] == "2006-2009"].groupby(["threshold_mm", "record"]):
        first = group.iloc[0]
        print(f"\n{mm} mm ({NOTE[mm]}), against {record}, {first['years']}: {first['district_days']} district-days, {first['events']} events, "
              f"{first['episodes']} episodes, event rate {first['event_rate']:.4f}")
        lines = [{"model": r["model"], "brier": round(r["brier"], 5), **{n: ci(r, n) for n in (
            "skill_vs_climatology", "skill_vs_corrected", "average_precision", "miss_rate", "false_alarm_ratio", "csi")},
            "by_episode": round(r["miss_rate_by_episode"], 3), "alerts/season": round(r["alerts_per_district_season"], 1)}
            for _, r in group.sort_values("brier").iterrows()]
        print(pd.DataFrame(lines).to_string(index=False))
    print("\nBy period: Brier skill against climatology")
    print(scores.pivot(index=["threshold_mm", "record", "scope", "events", "episodes"], columns="model", values="skill_vs_climatology").round(3).to_string())
    print("\nPaired differences, 2006-2009 (negative Brier or positive AP favours model_a)")
    print(pairs[pairs["scope"] == "2006-2009"].drop(columns="scope").round(5).to_string(index=False))


def main() -> None:
    table, _ = load_development_rows()
    predictions = pd.read_parquet(PREDICTIONS)
    rows, levels = add_alerts(add_events(predictions, table, development_splits()))
    rows = rows[rows["role"] == "evaluate"].reset_index(drop=True)
    unfair = rows.loc[rows["imerg"].isna(), ["threshold_mm", "evaluate", "district"]].drop_duplicates()
    print("Left out of the IMERG scores, no IMD event in training or no fair limit:\n" + (unfair.to_string(index=False) if len(unfair) else "none"))
    scores, pairs = score_all(rows, SCOPES, (CLIMATOLOGY, CORRECTED))
    raw = rows.assign(chance=rows["chance_uncalibrated"])
    calibration = (rows.assign(after=(rows["chance"] - rows["imd"]) ** 2, before=(raw["chance"] - rows["imd"]) ** 2)
                   .groupby(["threshold_mm", "model"])[["before", "after"]].mean().rename(columns=lambda c: f"brier_{c}_calibration").reset_index())
    bins, values, extreme, agreed = reliability_table(rows), value_table(rows), counts_204(table), misses_by_agreement(rows)
    for name, data in {"scores": scores, "differences": pairs, "alert_levels": levels, "reliability": bins, "relative_value": values,
                       "counts_204": extreme, "misses_by_agreement": agreed, "calibration_effect": calibration, "imerg_left_out": unfair}.items():
        if "threshold_mm" in data:
            data = data.assign(evidence=data["threshold_mm"].map(NOTE | {THRESHOLDS_MM[2]: "counts only"}))
        data.to_csv(REPORTS / f"baseline_{name}.csv", index=False, float_format="%.6f")
    for limit in NOTE:
        draw_reliability(bins, limit)
        draw_curves(rows, values, limit)
    show(scores, pairs)
    for data in (levels.pivot(index=["threshold_mm", "model"], columns="evaluate", values="alert_level"), levels.groupby(["threshold_mm", "evaluate"])[["calibration_events", "calibration_episodes"]].first(),
                 agreed.pivot(index=["threshold_mm", "event_seen_by", "events", "episodes"], columns="model", values="miss_rate"),
                 calibration, extreme, values.pivot(index=["threshold_mm", "record", "cost_loss"], columns="model", values="relative_value")):
        print("\n" + data.round(4).to_string())


if __name__ == "__main__":
    np.seterr(all="raise", under="ignore")
    main()
