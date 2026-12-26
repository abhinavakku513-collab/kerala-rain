"""Time splits. Development uses 2000-2009. 2010-2019 is the locked test."""
from __future__ import annotations

from dataclasses import dataclass

FIRST_YEAR = 2000
DEV_YEARS = tuple(range(2000, 2010))
TEST_YEARS = tuple(range(2010, 2020))
CALIBRATION_YEARS = 3


@dataclass(frozen=True)
class Split:
    train: tuple[int, ...]
    calibrate: tuple[int, ...]
    evaluate: int


def split_for(year: int) -> Split:
    """Train on everything before the 3 calibration years; evaluate on `year`."""
    cal = tuple(range(year - CALIBRATION_YEARS, year))
    train = tuple(range(FIRST_YEAR, year - CALIBRATION_YEARS))
    if len(train) < 3:
        raise ValueError(f"not enough training years before {year}")
    return Split(train, cal, year)


def refuse_locked(years, unlocked: bool = False) -> None:
    """Stop if any year belongs to the locked test. Only scripts/final_test.py may pass `unlocked`."""
    late = sorted({int(y) for y in years} - set(DEV_YEARS))
    if late and not unlocked:
        raise PermissionError(f"2010-2019 is locked until Phase 8: {late}")


def development_splits() -> list[Split]:
    return [split_for(y) for y in DEV_YEARS if y >= FIRST_YEAR + CALIBRATION_YEARS + 3]


def test_splits(unlocked: bool = False) -> list[Split]:
    if not unlocked:
        raise PermissionError("Test years are locked. See the run-final-test skill.")
    return [split_for(y) for y in TEST_YEARS]


test_splits.__test__ = False  # stop pytest collecting this function
