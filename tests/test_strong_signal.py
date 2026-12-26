"""Tests for the Strong signal choice. All rain here is synthetic."""
import numpy as np
import pandas as pd
import pytest

from kerala_rain import strong_signal as ss


def rows(chance, imd, start="2003-06-01", gap="5D") -> pd.DataFrame:
    return pd.DataFrame({"target_label": pd.date_range(start, periods=len(chance), freq=gap), "state": "Kerala", "district": "A",
                         "chance": chance, "imd": np.asarray(imd, float)})


def changes(**highs) -> pd.DataFrame:
    """Upper ends of the later-minus-earlier intervals, for BA, CA and CB: (1 week, 2 weeks)."""
    name = dict(zip("ABC", ss.METHODS, strict=True))
    return pd.DataFrame([{"rule_a": name[k[0]], "rule_b": name[k[1]], "miss_rate_by_episode_high_1w": v[0], "miss_rate_by_episode_high_2w": v[1]} for k, v in highs.items()])


def test_limited_level_keeps_to_the_days_and_does_not_split_ties():
    assert ss.limited_level([0.1, 0.2, 0.3, 0.4], 1, 2) == 0.3
    assert ss.limited_level([0.1, 0.3, 0.3, 0.3, 0.4], 1, 2) == 0.4
    assert ss.limited_level([0.3, 0.3, 0.3], 1, 2) == ss.NEVER
    assert ss.limited_level([0.1, 0.2, 0.3, 0.4], 2, 2) == 0.1


def test_half_right_level_stops_at_the_first_bad_step_from_the_top():
    p = np.repeat([0.12, 0.32, 0.62], [40, 40, 40])
    assert ss.half_right_level(p, np.repeat([1, 0, 1], 40)) == 0.05  # exactly half false is allowed
    p, y = np.repeat([0.12, 0.32, 0.62], [40, 50, 40]), np.repeat([1, 0, 1], [40, 50, 40])
    assert ss.half_right_level(p, y) == 0.35  # 10% would be fine alone, but 30% is not


def test_half_right_level_needs_enough_signals():
    assert ss.half_right_level(np.full(19, 0.9), np.ones(19)) == ss.NEVER
    assert ss.half_right_level(np.full(20, 0.9), np.ones(20)) == 0.05
    assert ss.half_right_level(np.full(50, 0.9), np.zeros(50)) == ss.NEVER


def test_a_strong_signal_is_always_a_signal():
    data = rows([0.1] * 5 + [0.2] * 5, [0] * 10)
    for method in ss.METHODS:
        assert ss.strong_level(method, data, 0.6) >= 0.6


def test_missing_values_and_unknown_methods_are_refused():
    with pytest.raises(ValueError, match="missing"):
        ss.strong_level(ss.FIXED, rows([0.1, np.nan], [0, 1]), 0.0)
    with pytest.raises(ValueError, match="unknown"):
        ss.strong_level("D", rows([0.1], [0]), 0.0)


def test_episodes_hit_counts_episodes_not_rows():
    data = rows([0.9] * 6, [1, 1, 1, 1, 1, 0], gap="1D").assign(alert=True)
    assert ss.episodes_hit(data) == 1
    assert ss.episodes_hit(rows([0.9] * 6, [1, 1, 1, 1, 1, 0]).assign(alert=[True, False, True, False, False, True])) == 2


def test_pass_mark():
    assert ss.passes(0.5, 10)
    assert not ss.passes(0.501, 10) and not ss.passes(0.2, 9) and not ss.passes(np.nan, 0)


def test_rule_keeps_the_simpler_method_unless_both_intervals_are_below_zero():
    a, b, c = ss.METHODS
    every = dict.fromkeys(ss.METHODS, True)
    assert ss.pick_method(every, changes(BA=(-0.1, 0.0), CA=(0.1, -0.1), CB=(-1, -1))) == a
    assert ss.pick_method(every, changes(BA=(-0.1, -0.1), CA=(-1, -1), CB=(0.1, 0.1))) == b
    assert ss.pick_method(every, changes(BA=(-0.1, -0.1), CA=(1, 1), CB=(-0.1, -0.1))) == c
    assert ss.pick_method(every | {b: False}, changes(BA=(-1, -1), CA=(0.1, 0.1), CB=(-1, -1))) == a
    assert ss.pick_method(every | {a: False}, changes(CB=(0.1, 0.1))) == b
    assert ss.pick_method(dict.fromkeys(ss.METHODS, False), changes(BA=(-1, -1))) is None
