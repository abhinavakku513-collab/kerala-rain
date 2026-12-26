"""Charts for the moisture and wind comparison, from the saved predictions. Fits nothing.

    python scripts/draw_extra.py      (run run_extra.py first)
"""
from __future__ import annotations

import pandas as pd
from run_extra import OUT, WITH_EXTRA
from score_baselines import (
    NOTE,
    REPORTS,
    STYLE,
    draw_curves,
    draw_reliability,
    reliability_table,
    value_table,
)

from kerala_rain.baselines import CLIMATOLOGY, load_development_rows
from kerala_rain.borrowing import NEITHER
from kerala_rain.scoring import add_events
from kerala_rain.splits import development_splits

SHOWN = (CLIMATOLOGY, NEITHER, WITH_EXTRA)


def main() -> None:
    table, _ = load_development_rows()
    rows = add_events(pd.read_parquet(OUT).query("model in @SHOWN"), table, development_splits()).query("role == 'evaluate'")
    STYLE.update({NEITHER: ("#257de0", "-"), WITH_EXTRA: ("#f47230", "-.")})
    bins, values = reliability_table(rows, SHOWN), value_table(rows, SHOWN)
    for name, data in {"reliability": bins, "relative_value": values}.items():
        data.assign(evidence=data["threshold_mm"].map(NOTE)).to_csv(REPORTS / f"extra_{name}.csv", index=False, float_format="%.6f")
    for limit in NOTE:
        draw_reliability(bins, limit, SHOWN, "extra")
        draw_curves(rows, values, limit, SHOWN, "extra", "Moisture and wind comparison")


if __name__ == "__main__":
    main()
