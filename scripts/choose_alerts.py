"""Phase 7: alert levels for 2006-2009, from saved predictions. Fits no weather model and never reads 2010-2019.

    python scripts/choose_alerts.py      (needs run_baselines.py and run_extra.py first)

Each level is set on IMD events of the split's three calibration years, then used unchanged on the evaluated year.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from run_baselines import PREDICTIONS as BASELINES
from run_baselines import WORKERS
from run_extra import OUT as EXTRA
from run_extra import WITH_EXTRA
from score_baselines import COST_LOSS, NOTE, REPORTS, SCOPES

from kerala_rain.alert_rules import (
    MEASURES,
    against_target,
    prefer_recency,
    score_rules,
    value_by_cost,
    wider,
)
from kerala_rain.baselines import (
    CORRECTED,
    LIGHTGBM,
    load_development_rows,
)
from kerala_rain.borrowing import NEITHER
from kerala_rain.scoring import (
    ROW,
    Scope,
    add_alerts,
    add_events,
    misses_by_agreement,
    record_views,
)
from kerala_rain.splits import DEV_YEARS, development_splits

MINE, SIMPLE = WITH_EXTRA, CORRECTED
MODELS = (LIGHTGBM, MINE, SIMPLE)
TARGETS = (0.05, 0.10, 0.20, 0.30)
MAIN_TARGET, MAIN = 0.10, 64.5
WEIGHTS = {"equal": 1.0, "recency": 0.8}
RAW_RULE, EVERY_DAY = "raw forecast average passes the limit", "alert every day"
WHOLE = SCOPES[0][0]


def rule_name(model: str, weights: str, target: float) -> str:
    return f"{model}, {weights}, {target:.0%} target"


def half_rule(model: str) -> str:
    return f"{model}, chance at least 50%"


def load_rows(table: pd.DataFrame) -> pd.DataFrame:
    """The three models on identical rows, with events by both records."""
    extra, base = pd.read_parquet(EXTRA), pd.read_parquet(BASELINES)
    parts = [extra[extra["model"] == NEITHER].assign(model=LIGHTGBM), extra[extra["model"] == MINE], base[base["model"] == SIMPLE]]
    keys = ["threshold_mm", "evaluate", *ROW]
    made = pd.concat(parts, ignore_index=True)[[*keys, "role", "model", "chance"]]
    made = made[made.groupby(keys)["model"].transform("nunique") == len(MODELS)].reset_index(drop=True)
    if not made["target_label"].dt.year.isin(DEV_YEARS).all():
        raise PermissionError("2010-2019 is locked until Phase 8")
    return add_events(made, table, development_splits())


def all_rules(rows: pd.DataFrame, table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(alerts of every rule in the evaluated years, alert levels)."""
    parts, levels = [], []
    for name, factor in WEIGHTS.items():
        for target in TARGETS:
            made, level = add_alerts(rows, target, factor)
            for frame, store in ((made, parts), (level, levels)):
                store.append(frame.assign(rule=[rule_name(m, name, target) for m in frame["model"]], weights=name, target=target))
    parts = [p[p["role"] == "evaluate"] for p in parts]
    now = rows[rows["role"] == "evaluate"]
    parts.append(now.assign(rule=now["model"].map(half_rule), alert=now["chance"] >= 0.5))
    one = now[now["model"] == MINE].merge(table[[*ROW, "fc2_mean_mm"]], on=ROW, how="left", validate="many_to_one")
    parts.append(one.assign(rule=RAW_RULE, alert=one["fc2_mean_mm"] >= one["threshold_mm"]))
    parts.append(one.assign(rule=EVERY_DAY, alert=True))
    keep = [*ROW, "threshold_mm", "evaluate", "rule", "alert", "imd", "imerg"]
    return pd.concat([p[keep] for p in parts], ignore_index=True), pd.concat(levels, ignore_index=True)


def comparisons() -> list[tuple[str, str]]:
    mine = rule_name(MINE, "equal", MAIN_TARGET)
    pairs = [(rule_name(m, "recency", t), rule_name(m, "equal", t)) for m in MODELS for t in TARGETS]
    pairs += [(rule_name(m, "equal", t), rule_name(m, "equal", MAIN_TARGET)) for m in MODELS for t in TARGETS if t != MAIN_TARGET]
    return pairs + [(mine, other) for other in (rule_name(LIGHTGBM, "equal", MAIN_TARGET), rule_name(SIMPLE, "equal", MAIN_TARGET), half_rule(MINE), RAW_RULE, EVERY_DAY)]


def score_one(job: tuple[pd.DataFrame, str, dict, list[tuple[str, str]]]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    view, column, keys, pairs = job
    return *score_rules(view, column, pairs), keys


def score_everything(alerts: pd.DataFrame, levels: pd.DataFrame, scopes: list[Scope] | None = None,
                     pairs: list[tuple[str, str]] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every limit, period and record. A rule without enough evidence in any of the years gets no result, only a note."""
    jobs = [(view, column, {"threshold_mm": mm, "scope": scope, "record": record}, pairs or comparisons()) for mm, by_limit in alerts.groupby("threshold_mm")
            for scope, pick in scopes or SCOPES for record, column, view in record_views(by_limit[pick(by_limit)])]
    with ProcessPoolExecutor(WORKERS) as pool:
        done = list(pool.map(score_one, jobs))
    thin, scores, changes = levels[~levels["enough_evidence"]], [], []
    for (one, two, keys), (view, *_) in zip(done, jobs, strict=True):
        here = thin[(thin["threshold_mm"] == keys["threshold_mm"]) & thin["evaluate"].isin(view["evaluate"].unique())]
        short = here.groupby("rule")["evaluate"].agg(lambda y: ", ".join(map(str, y)))
        one = one.assign(**keys, note=one["rule"].map(short).map(lambda y: "" if pd.isna(y) else f"always alert: too little evidence ({y})"))
        one.loc[one["note"] != "", [c for c in one if c.startswith(MEASURES)]] = np.nan
        scores.append(one)
        changes.append(two[~(two["rule_a"].isin(short.index) | two["rule_b"].isin(short.index))].assign(**keys))
    front = ["threshold_mm", "scope", "record"]
    out = [pd.concat(p, ignore_index=True) for p in (scores, changes)]
    return tuple(d[front + [c for c in d if c not in front]] for d in out)


def judge(scores: pd.DataFrame, levels: pd.DataFrame) -> pd.DataFrame:
    """Target beside measured miss rate, with the wider interval, for rules that have a target."""
    known = levels.drop_duplicates("rule")[["rule", "model", "weights", "target"]]
    out = scores.merge(known, on="rule", validate="many_to_one")
    for name in ("miss_rate_by_episode", "miss_rate"):
        ends = [wider(r, name) for _, r in out.iterrows()]
        out[f"{name}_low"], out[f"{name}_high"] = zip(*ends, strict=True)
        out[f"{name}_result"] = ["" if r["note"] else against_target(r[name], r[f"{name}_low"], r["target"]) for _, r in out.iterrows()]
    return out[["threshold_mm", "scope", "record", "model", "weights", "target", "events", "episodes", *(f"{n}{e}" for n in ("miss_rate_by_episode", "miss_rate") for e in ("", "_low", "_high", "_result")),
                "false_alarm_ratio", "csi", "alerts_per_district_season", "false_alarms_per_district_season", "note"]]


def main() -> None:
    table, _ = load_development_rows()
    alerts, levels = all_rules(load_rows(table), table)
    scores, changes = score_everything(alerts, levels)
    judged = judge(scores, levels)
    agreed = misses_by_agreement(alerts.rename(columns={"rule": "model"})).rename(columns={"model": "rule"})
    short = levels[~levels["enough_evidence"]].groupby(["threshold_mm", "rule"]).size()
    agreed = agreed[[(mm, r) not in short.index for mm, r in zip(agreed["threshold_mm"], agreed["rule"], strict=True)]]
    values = pd.concat([value_by_cost(g, COST_LOSS).assign(threshold_mm=mm) for mm, g in alerts.groupby("threshold_mm")], ignore_index=True)
    values = values[[(mm, r) not in short.index for mm, r in zip(values["threshold_mm"], values["rule"], strict=True)]]

    here = scores[(scores["threshold_mm"] == MAIN) & (scores["scope"] == WHOLE) & (scores["record"] == "IMD")].set_index("rule")
    equal, recent = (rule_name(MINE, w, MAIN_TARGET) for w in WEIGHTS)
    change = changes[(changes["threshold_mm"] == MAIN) & (changes["scope"] == WHOLE) & (changes["record"] == "IMD") & (changes["rule_a"] == recent) & (changes["rule_b"] == equal)].iloc[0]
    use = prefer_recency(here.loc[equal], here.loc[recent], change, MAIN_TARGET)
    choice = pd.DataFrame([{"model": MINE, "threshold_mm": MAIN, "target": MAIN_TARGET, "weights_chosen": "recency" if use else "equal",
                            **{f"{k}_{n}": here.loc[r, n] for k, r in (("equal", equal), ("recency", recent)) for n in ("miss_rate_by_episode", "false_alarm_ratio")}}])
    for name, data in {"levels": levels, "scores": scores, "targets": judged, "differences": changes, "misses_by_agreement": agreed, "relative_value": values, "weights_choice": choice}.items():
        data.assign(evidence=data["threshold_mm"].map(NOTE)).to_csv(REPORTS / f"alert_{name}.csv", index=False, float_format="%.6f")

    pd.set_option("display.width", 260, "display.max_colwidth", 70)
    print(levels[(levels["threshold_mm"] == MAIN)].pivot(index=["model", "weights", "target"], columns="evaluate", values="alert_level").round(4).to_string())
    print("\nToo little evidence:\n" + levels[~levels["enough_evidence"]][["threshold_mm", "rule", "evaluate", "weighted_evidence", "evidence_needed"]].to_string(index=False))
    show = judged[(judged["scope"] == WHOLE) & judged["record"].isin(["IMD", "IMERG"])]
    print("\n" + show.drop(columns=["scope"]).round(3).to_string(index=False))
    print("\nBy period, my method, equal weights\n" + judged[(judged["model"] == MINE) & (judged["weights"] == "equal") & (judged["threshold_mm"] == MAIN) & judged["target"].isin([0.1, 0.2])]
          .drop(columns=["threshold_mm", "model", "weights", "note"]).round(3).to_string(index=False))
    print("\nSimple rules\n" + scores[(scores["scope"] == WHOLE) & (scores["threshold_mm"] == MAIN) & ~scores["rule"].str.contains("target")][["record", "rule", *MEASURES]].round(3).to_string(index=False))
    print("\nDifferences, 2-week blocks\n" + changes[(changes["scope"] == WHOLE) & (changes["threshold_mm"] == MAIN)][["record", "rule_a", "rule_b", *(f"{n}{e}" for n in ("miss_rate_by_episode", "false_alarm_ratio", "false_alarms_per_district_season") for e in ("", "_low_2w", "_high_2w", "_verdict_1w", "_verdict_2w"))]].round(3).to_string(index=False))
    print("\nBy who saw the event\n" + agreed[(agreed["threshold_mm"] == MAIN) & agreed["rule"].str.startswith(MINE)].round(3).to_string(index=False))
    print("\n" + choice.T.to_string())


if __name__ == "__main__":
    main()
