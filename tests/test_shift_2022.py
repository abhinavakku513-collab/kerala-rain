"""The look at 2022 must read a late forecast as shift -1, and never average over a missing district. Made-up data only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from explain_shift_2022 import daily_mean, shifts

DAYS = pd.date_range("2022-06-01", periods=60)
RAIN = pd.Series(np.random.default_rng(1).gamma(1, 10, 60), index=DAYS)


def test_late_forecast_is_shift_minus_one_and_a_good_one_is_shift_zero():
    late = RAIN.shift(1).dropna()  # what fell on day D-1 is forecast for day D
    assert shifts(late, RAIN)["highest"] == "shift -1"
    assert shifts(RAIN, RAIN)["highest"] == "shift 0"


def test_a_day_with_a_missing_district_is_missing():
    rows = pd.DataFrame({"day": [DAYS[0], DAYS[0], DAYS[1], DAYS[1]], "mm": [1.0, np.nan, 2.0, 4.0]})
    means = daily_mean(rows, "day", "mm")
    assert np.isnan(means.iloc[0]) and means.iloc[1] == 3
