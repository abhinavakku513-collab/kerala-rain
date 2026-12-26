"""Weights of the 19 helper districts in every split, and why Kodagu's is low. No model is involved.

    python scripts/explain_similarity.py

The formula is the one in SPEC section 6. This script explains it and changes nothing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from kerala_rain.baselines import load_development_rows
from kerala_rain.borrowing import TAUS
from kerala_rain.model_table import TERRAIN
from kerala_rain.observations import ROOT
from kerala_rain.split_features import (
    DESCRIPTIONS,
    PLACE,
    rain_descriptions,
    similarity_weights,
    training_rows,
)
from kerala_rain.splits import Split, development_splits

REPORTS = ROOT / "reports"
LOOK_AT = ("Kodagu", "Theni")


def descriptions(table: pd.DataFrame, split: Split) -> pd.DataFrame:
    terrain = training_rows(table, split).groupby(PLACE)[list(TERRAIN)].first()
    return terrain.join(rain_descriptions(table, split))[list(DESCRIPTIONS)]


def rank_match(table: pd.DataFrame, split: Split) -> pd.DataFrame:
    """Rank correlation of daily IMD rain between districts, training years. Not used by the formula."""
    return training_rows(table, split).pivot(index="target_label", columns="district", values="imd_max_mm").corr("spearman")


def weights(table: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for split in development_splits():
        base = similarity_weights(table, split, 1.0)
        for tau in TAUS:
            base[f"weight_tau_{tau:g}"] = similarity_weights(table, split, tau)["weight"]
        rank = rank_match(table, split)
        base["rain_rank_correlation"] = [rank.loc[d, k] for (_, d), k in base["closest_kerala"].items()]
        parts.append(base.drop(columns="weight").reset_index().assign(evaluate=split.evaluate))
    out = pd.concat(parts, ignore_index=True)
    return out[out["state"] != "Kerala"].sort_values(["evaluate", "distance"], ignore_index=True)


def gaps(table: pd.DataFrame) -> pd.DataFrame:
    """Each description's share of the squared distance to every Kerala district."""
    parts = []
    for split in development_splits():
        raw = descriptions(table, split)
        z = (raw - raw.mean()) / raw.std(ddof=0)
        rank = rank_match(table, split)
        for name in LOOK_AT:
            here, raw_here = z.xs(name, level="district").iloc[0], raw.xs(name, level="district").iloc[0]
            for (_, k), other in z.loc[["Kerala"]].iterrows():
                squared = (here - other) ** 2
                for c in DESCRIPTIONS:
                    parts.append({"evaluate": split.evaluate, "district": name, "kerala_district": k, "distance": np.sqrt(squared.sum()),
                                  "rain_rank_correlation": rank.loc[name, k], "description": c, "value": raw_here[c],
                                  "kerala_value": raw.loc[("Kerala", k), c], "gap_in_sd": here[c] - other[c], "share_of_squared_distance": squared[c] / squared.sum()})
    return pd.DataFrame(parts)


def main() -> None:
    table, _ = load_development_rows(helpers=True)
    every, why = weights(table), gaps(table)
    every.to_csv(REPORTS / "similarity_weights.csv", index=False, float_format="%.4f")
    why.to_csv(REPORTS / "similarity_gaps.csv", index=False, float_format="%.4f")
    print(every.pivot(index=["state", "district"], columns="evaluate", values="weight_tau_1").round(3).to_string())
    print(every[every["evaluate"] == 2009].round(3).to_string(index=False))
    for name in LOOK_AT:
        one = why[why["district"] == name]
        near = one[one["kerala_district"].isin(["Wayanad", "Idukki", "Palakkad", "Kannur"]) & one["evaluate"].isin([2006, 2009])]
        print(f"\n{name}\n" + near.drop(columns="district").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
