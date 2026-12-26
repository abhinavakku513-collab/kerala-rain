"""Phase 7 charts from the saved tables. Fits and scores nothing.

    python scripts/draw_alerts.py      (run choose_alerts.py first)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from choose_alerts import (
    EVERY_DAY,
    MAIN,
    MINE,
    RAW_RULE,
    TARGETS,
    WHOLE,
    half_rule,
    rule_name,
)
from score_baselines import INK, MUTED, RECORD_STYLE, REPORTS, save, tidy

TOP = {"miss_rate_by_episode": ("Measured miss rate per episode", 0.55), "false_alarm_ratio": ("Share of alerts that were false", 1.0),
       "alerts_per_district_season": ("Alert days per district per season", 122)}


def draw_tradeoff(targets: pd.DataFrame, scores: pd.DataFrame, whole: str = WHOLE, folder: Path = REPORTS) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), layout="constrained")
    here = targets[(targets["threshold_mm"] == MAIN) & (targets["scope"] == whole) & (targets["model"] == MINE) & (targets["weights"] == "equal")]
    daily = scores[(scores["threshold_mm"] == MAIN) & (scores["scope"] == whole) & (scores["rule"] == EVERY_DAY)].set_index("record")
    for ax, (name, (label, top)) in zip(axes, TOP.items(), strict=True):
        for shift, side, (record, (color, marker)) in zip((-0.5, 0.5), (-1, 1), RECORD_STYLE.items(), strict=True):
            one = here[here["record"] == record].sort_values("target")
            if name == "alerts_per_district_season" and record != "IMD":
                continue  # the alerts are the same whichever record judges them
            x, y = 100 * one["target"] + (shift if name == "miss_rate_by_episode" else 0), one[name]
            if name == "miss_rate_by_episode":
                ax.vlines(x, one[f"{name}_low"], one[f"{name}_high"], color=color, lw=2)
            ax.plot(x, y, color=color, lw=0 if name == "miss_rate_by_episode" else 2, marker=marker, ms=8, mec="white", mew=1.5, label=f"Against {record} ({one['events'].iloc[0]} events, {one['episodes'].iloc[0]} episodes)")
            for a, b in zip(x, y, strict=True):
                text = f"{b:.0f}" if top > 1 else f"{b:.0%}"
                if name == "miss_rate_by_episode":
                    ax.annotate(text, (a, b), (6 * side, 0), textcoords="offset points", fontsize=8.5, color=INK, ha="right" if side < 0 else "left", va="center",
                                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})
                else:
                    ax.annotate(text, (a, b), (0, 13 if record == "IMERG" else -16), textcoords="offset points", fontsize=8.5, color=INK, ha="center",
                                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5}, va="center")
        ax.set(xlim=(0, 35), ylim=(0, top), xlabel="Miss-rate target")
        ax.set_xticks([100 * t for t in TARGETS], labels=[f"{t:.0%}" for t in TARGETS])
        ax.set_title(label, fontsize=10.5, color=INK)
        if top <= 1:
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
        tidy(ax)
    axes[0].plot([0, 35], [0, 0.35], color=MUTED, lw=1, ls=":", label="Measured equals target")
    axes[1].axhline(daily.loc["IMD", "false_alarm_ratio"], color=MUTED, lw=1, ls="--", label="Alert every day, against IMD")
    axes[2].axhline(daily.loc["IMD", "alerts_per_district_season"], color=MUTED, lw=1, ls="--")
    axes[2].text(34, daily.loc["IMD", "alerts_per_district_season"] - 2, "alert every day", fontsize=8.5, color=INK, ha="right", va="top")
    handles = {label: h for ax in axes for h, label in zip(*ax.get_legend_handles_labels(), strict=True)}
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=4, fontsize=9, frameon=False)
    fig.suptitle(f"What each miss-rate target costs, at least {MAIN} mm (levels set with IMD)\nKerala, June-September {whole}. Bars: the wider of the 1-week and 2-week 95% intervals", fontsize=12, color=INK)
    save(fig, "alert_tradeoff_64.png", folder)


def draw_value(values: pd.DataFrame, period: str = WHOLE, folder: Path = REPORTS) -> None:
    lines = {rule_name(MINE, "equal", 0.1): ("10% target", "#257de0", "-"), rule_name(MINE, "equal", 0.2): ("20% target", "#f47230", "-"),
             half_rule(MINE): ("Chance at least 50%", "#00b894", "--"), RAW_RULE: ("Raw forecast average passes 64.5 mm", "#8e44ad", "-.")}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True, layout="constrained")
    for ax, record in zip(axes, RECORD_STYLE, strict=True):
        for rule, (label, color, dash) in lines.items():
            one = values[(values["threshold_mm"] == MAIN) & (values["record"] == record) & (values["rule"] == rule)]
            ax.plot(one["cost_loss"], one["relative_value"], color=color, ls=dash, lw=2, marker="o", ms=5, label=label if record == "IMD" else None)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set(xscale="log", ylim=(-1, 1), xlabel="Cost of acting / loss avoided (log scale, not a real Kerala cost)")
        ax.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5], labels=["0.01", "0.02", "0.05", "0.1", "0.2", "0.5"])
        ax.minorticks_off()
        ax.set_title(f"Against {record}", fontsize=10.5, color=INK)
        tidy(ax)
    axes[0].set_ylabel("Relative value (1 = perfect, 0 = no help)", fontsize=9, color=INK)
    fig.legend(loc="outside lower center", ncols=4, fontsize=9, frameon=False)
    fig.suptitle(f"Who would each alert rule help? At least {MAIN} mm, Kerala, June-September {period}\nLines that leave the bottom fall below -1", fontsize=12, color=INK)
    save(fig, "alert_value_64.png", folder)


def main() -> None:
    targets, scores, values = (pd.read_csv(REPORTS / f"alert_{n}.csv") for n in ("targets", "scores", "relative_value"))
    draw_tradeoff(targets, scores)
    draw_value(values)


if __name__ == "__main__":
    main()
