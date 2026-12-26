"""The dashboard must show the saved values, and must not invent any for a day without data."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from kerala_rain import dashboard_data as data


def saved(tmp_path, **change):
    row = {"init_date": pd.Timestamp("2018-08-13"), "target_label": pd.Timestamp("2018-08-15"), "district": "Idukki", "evaluate": 2018, "chance": 0.4, "alert": True,
           "imd_max_mm": 90.0, "imerg_max_mm": 50.0, "imd": 1.0, "imerg": 0.0, "role": "evaluate", "threshold_mm": 64.5, "model": data.MODEL}
    others = [{**row, "role": "calibrate", "chance": 0.1}, {**row, "threshold_mm": 115.6, "chance": 0.2}, {**row, "model": "climatology", "chance": 0.3}]
    pd.DataFrame([{**row, **change}, *others]).to_parquet(tmp_path / "predictions.parquet")
    return tmp_path


def test_only_the_main_model_on_test_years_is_read(tmp_path):
    rows = data.load_predictions(saved(tmp_path))
    assert rows["chance"].tolist() == [0.4]
    assert rows["records"].tolist() == [data.IMD_ONLY]


def test_a_file_without_the_main_model_is_refused(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        data.load_predictions(saved(tmp_path, model="other"))


def test_a_day_without_data_is_empty(tmp_path):
    rows = data.load_predictions(saved(tmp_path))
    assert data.day_rows(rows, date(2018, 1, 1)).empty
    assert len(data.day_rows(rows, date(2018, 8, 15))) == 1


@pytest.mark.parametrize(("imd", "imerg", "words"), [(1, 1, "Both"), (1, 0, "IMD only"), (0, 1, "IMERG only"), (0, 0, "Neither"), (0, np.nan, "Not comparable")])
def test_seen_by(imd, imerg, words):
    assert data.seen_by(imd, imerg) == words


def test_times_match_the_spec_example():
    # SPEC section 4: start 14 Aug 2018, lead 2, label 16 Aug
    times = data.times_ist(pd.Series({"init_date": pd.Timestamp("2018-08-14"), "target_label": pd.Timestamp("2018-08-16")}))
    assert times == {"forecast": "14 Aug 2018, 05:30 IST", "start": "15 Aug 2018, 08:30 IST", "end": "16 Aug 2018, 08:30 IST"}


def test_verdict_words():
    row = {"note": np.nan, "episodes": 12, "miss_rate_by_episode_result": "at or below target"}
    assert data.verdict(row) == "met"
    assert data.verdict({**row, "episodes": 9}) == "too few episodes to judge"
    assert data.verdict({**row, "note": "always alert: too little evidence (2013)"}).startswith("always alert")


def test_the_dashboard_cannot_fit_or_write():
    text = (data.ROOT / "app" / "dashboard.py").read_text(encoding="utf-8") + (data.ROOT / "src" / "kerala_rain" / "dashboard_data.py").read_text(encoding="utf-8")
    for word in ("sklearn", "lightgbm", ".fit(", "to_parquet", "to_csv", "write_text", "unlocked", "choose_threshold"):
        assert word not in text


def test_every_page_opens_and_an_empty_day_says_so():
    testing = pytest.importorskip("streamlit.testing.v1", reason="run in .venv-app")
    if not (data.FINAL / "predictions.parquet").exists():
        pytest.skip("no saved predictions here")
    app = testing.AppTest.from_file(str(data.ROOT / "app" / "dashboard.py"), default_timeout=60).run()
    assert not app.exception
    assert any("Not an official warning" in m.value for m in app.markdown)
    app.date_input(key="day").set_value(date(2018, 1, 1)).run()
    assert not app.exception
    assert any("No saved forecast" in w.value for w in app.warning)


def test_the_false_alarm_ratio_is_named_correctly():
    text = (data.ROOT / "app" / "dashboard.py").read_text(encoding="utf-8").lower()
    assert "false alarm rate" not in text
    assert "false alarm ratio (share of alerts that were false)" in text
