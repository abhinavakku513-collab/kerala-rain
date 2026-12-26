"""Owner's rule before Phase 7: do the moisture, CAPE and wind features survive 2-week blocks? Fits nothing.

    python scripts/recheck_extra.py      (needs the predictions saved by run_extra.py)

Keep them only if the 2-week 95% interval of the Brier change against IMD at 64.5 mm is wholly below zero.
"""
from __future__ import annotations

import pandas as pd
from run_extra import MAIN, OUT, WITH_EXTRA
from score_baselines import REPORTS

from kerala_rain.baselines import load_development_rows
from kerala_rain.borrowing import NEITHER
from kerala_rain.scoring import (
    add_events,
    block_numbers,
    interval,
    record_views,
    verdict,
    week_draws,
    weekly_sum,
    wide,
)
from kerala_rain.splits import development_splits

# (name, weeks in a block, first week paired from, does it decide?)
BLOCKS = (("1 week", 1, 0, False), ("2 weeks", 2, 0, True), ("2 weeks, paired from the second week", 2, 1, False))


def keep(high: float) -> bool:
    """The owner's rule: the whole interval must be below zero."""
    return high < 0


def main() -> None:
    table, _ = load_development_rows()
    saved = pd.read_parquet(OUT).query("model in [@WITH_EXTRA, @NEITHER] and role == 'evaluate' and threshold_mm == @MAIN")
    out = []
    for record, column, view in record_views(add_events(saved, table, development_splits())):
        chance, y = wide(view, "chance"), wide(view, column).iloc[:, 0].to_numpy()
        change = ((chance[WITH_EXTRA] - y) ** 2 - (chance[NEITHER] - y) ** 2).to_numpy()
        dates = chance.index.get_level_values("target_label").to_series()
        for name, weeks, start, decides in BLOCKS:
            block = block_numbers(dates, weeks, start)
            draws = week_draws(block.max() + 1)
            low, high = interval(weekly_sum(change, block, draws) / weekly_sum(change * 0 + 1, block, draws))
            out.append({"record": record, "threshold_mm": MAIN, "district_days": len(y), "events": int(y.sum()), "blocks_of": name, "blocks": block.max() + 1,
                        "brier_change": change.mean(), "low": low, "high": high, "verdict": verdict(low, high), "decides": decides and record == "IMD"})
    result = pd.DataFrame(out)
    answer = keep(result.loc[result["decides"], "high"].item())
    result.assign(keep_features=answer).to_csv(REPORTS / "extra_two_week_check.csv", index=False, float_format="%.7f")
    print(result.to_string(index=False))
    print(f"\nRULE: keep the features? {'YES' if answer else 'NO, go back to neither'}")


if __name__ == "__main__":
    main()
