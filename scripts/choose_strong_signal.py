"""Added after the final test: choose how to set "Strong signal", on 2006-2009 only, by the rule in docs/DECISIONS.md.

    python scripts/choose_strong_signal.py      (needs run_baselines.py and run_extra.py first)

Fits no weather model and never reads 2010-2019. These are project signals, not IMD warnings.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from choose_alerts import MAIN, MAIN_TARGET, MINE, load_rows, score_everything
from score_baselines import REPORTS, SCOPES

from kerala_rain.alert_rules import MEASURES, wider
from kerala_rain.baselines import load_development_rows
from kerala_rain.scoring import ROW, add_alerts, misses_by_agreement
from kerala_rain.strong_signal import (
    METHODS,
    episodes_hit,
    passes,
    pick_method,
    strong_level,
)

SIGNAL = "Signal (today's level)"
LABEL = "added after the final test"
WHOLE = SCOPES[0][0]


def all_signals(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(evaluated rows for Signal and the three methods, their levels)."""
    made, signal = add_alerts(rows, MAIN_TARGET)
    parts, levels = [made[made["role"] == "evaluate"].assign(rule=SIGNAL)], [signal.assign(rule=SIGNAL)]
    for one in signal.to_dict("records"):
        year = rows[rows["evaluate"] == one["evaluate"]]
        old, now = year[year["role"] == "calibrate"], year[year["role"] == "evaluate"]
        for method in METHODS:
            level = strong_level(method, old, one["alert_level"])
            parts.append(now.assign(rule=method, alert=now["chance"] >= level))
            levels.append(pd.DataFrame([one | {"rule": method, "alert_level": level}]))
    keep = [*ROW, "threshold_mm", "evaluate", "rule", "chance", "alert", "imd", "imerg"]
    return pd.concat([p[keep] for p in parts], ignore_index=True), pd.concat(levels, ignore_index=True)


def main() -> None:
    table, _ = load_development_rows()
    rows = load_rows(table)
    rows = rows[(rows["threshold_mm"] == MAIN) & (rows["model"] == MINE)]
    alerts, levels = all_signals(rows)
    pairs = [(later, earlier) for earlier, later in combinations(METHODS, 2)] + [(m, SIGNAL) for m in METHODS]
    scores, changes = score_everything(alerts, levels, SCOPES, pairs)
    for name in MEASURES:
        scores[f"{name}_low"], scores[f"{name}_high"] = zip(*(wider(r, name) for _, r in scores.iterrows()), strict=True)
    agreed = misses_by_agreement(alerts.rename(columns={"rule": "model"})).rename(columns={"model": "rule"})

    def main_part(d: pd.DataFrame) -> pd.DataFrame:
        return d[(d["scope"] == WHOLE) & (d["record"] == "IMD")]

    imd = main_part(scores).set_index("rule")
    hits = {m: episodes_hit(alerts[alerts["rule"] == m]) for m in METHODS}
    passed = {m: passes(imd.loc[m, "false_alarm_ratio"], hits[m]) for m in METHODS}
    pick = pick_method(passed, main_part(changes))
    now = rows[rows["role"] == "evaluate"]
    frozen = strong_level(pick, now, levels.loc[levels["rule"] == SIGNAL, "alert_level"].max()) if pick else np.nan
    choice = pd.DataFrame([{"rule": m, "false_alarm_ratio": imd.loc[m, "false_alarm_ratio"], "episodes_hit": hits[m], "passes": passed[m],
                            "miss_rate_by_episode": imd.loc[m, "miss_rate_by_episode"], "picked": m == pick, "frozen_level": frozen if m == pick else np.nan} for m in METHODS])
    for name, data in {"levels": levels, "scores": scores, "differences": changes, "misses_by_agreement": agreed, "choice": choice}.items():
        data.assign(label=LABEL).to_csv(REPORTS / f"strong_signal_{name}.csv", index=False, float_format="%.6f")

    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(levels.pivot(index="rule", columns="evaluate", values="alert_level").round(4).to_string())
    ends = [f"{n}{e}" for n in MEASURES[:3] for e in ("", "_low", "_high")]
    print("\n" + scores[["scope", "record", "rule", "events", "episodes", *ends, *MEASURES[3:]]].round(3).to_string(index=False))
    miss = [f"miss_rate_by_episode{e}" for e in ("", "_low_1w", "_high_1w", "_low_2w", "_high_2w")]
    print("\n" + changes[changes["scope"] == WHOLE][["record", "rule_a", "rule_b", *miss]].round(3).to_string(index=False))
    print("\n" + agreed.round(3).to_string(index=False))
    print("\n" + choice.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
