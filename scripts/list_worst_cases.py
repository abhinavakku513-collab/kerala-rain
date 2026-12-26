"""The 5 worst misses and 5 worst false alarms of the final test, main model, 64.5 mm, 10% target. Fits nothing.

    python scripts/list_worst_cases.py      (run final_test.py first)

Fixed before looking: a miss is an event recorded by IMD without an alert, worst = most IMD rain. A false alarm is an
alert without an IMD event, worst = highest chance. Writes reports/final_worst_cases.csv.
"""
import pandas as pd

MODEL, LIMIT, SHOWN = "with moisture and wind", 64.5, 5
KEYS = ["target_label", "district"]
EXTRA = ["fc2_mean_mm", "fc2_max_mm", "fc2_members_64", "fc3_mean_mm", "fc2_nearby_max_mm"]


def main() -> None:
    rows = pd.read_parquet("reports/final/predictions.parquet", filters=[("model", "==", MODEL), ("threshold_mm", "==", LIMIT), ("role", "==", "evaluate")])
    levels = pd.read_csv("reports/final/levels_10.csv").query("model == @MODEL and threshold_mm == @LIMIT").set_index("evaluate")["alert_level"]
    forecast = pd.read_parquet("data/interim/model_table.parquet", columns=[*KEYS, "state", *EXTRA], filters=[("state", "==", "Kerala"), ("year", ">=", 2010)])
    rows = rows.merge(forecast.drop(columns="state"), on=KEYS, validate="one_to_one").assign(level=rows["evaluate"].map(levels).to_numpy())
    day = rows.groupby("target_label")
    rows["districts_with_imd_event"] = day["imd"].transform("sum").astype(int)
    rows["kerala_imd_max_mm"] = day["imd_max_mm"].transform("max")
    near = rows.set_index(KEYS)["imd_max_mm"]
    for name, shift in {"imd_day_before_mm": -1, "imd_day_after_mm": 1}.items():
        rows[name] = near.reindex(pd.MultiIndex.from_arrays([rows["target_label"] + pd.Timedelta(days=shift), rows["district"]])).to_numpy()
    misses = rows[(rows["imd"] == 1) & ~rows["alert"]].nlargest(SHOWN, "imd_max_mm")
    false = rows[(rows["imd"] == 0) & rows["alert"]].nlargest(SHOWN, "chance")
    out = pd.concat([misses.assign(kind="miss"), false.assign(kind="false alarm")])
    columns = ["kind", *KEYS, "chance", "level", "imd_max_mm", "imerg_max_mm", "imerg", *EXTRA, "imd_day_before_mm", "imd_day_after_mm", "districts_with_imd_event", "kerala_imd_max_mm"]
    out[columns].to_csv("reports/final_worst_cases.csv", index=False, float_format="%.4f")
    print(f"{((rows['imd'] == 1) & ~rows['alert']).sum()} misses and {((rows['imd'] == 0) & rows['alert']).sum()} false alarms in all")
    print(out[columns].set_index("kind").T.to_string())


if __name__ == "__main__":
    main()
