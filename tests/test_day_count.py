from datetime import date
from decimal import Decimal

import pytest

from bondforge.models.bond import DayCountConvention
from bondforge.conventions.day_count import year_fraction


def test_act_365_fixed():

    result = year_fraction(
        date(2026, 1, 1),
        date(2026, 4, 11),
        DayCountConvention.ACT_365_FIXED,
    )

    assert result == Decimal(100) / Decimal(365)


def test_act_360():

    result = year_fraction(
        date(2026, 1, 1),
        date(2026, 4, 11),
        DayCountConvention.ACT_360,
    )

    assert result == Decimal(100) / Decimal(360)


def test_same_date():

    result = year_fraction(
        date(2026, 1, 1),
        date(2026, 1, 1),
        DayCountConvention.ACT_365_FIXED,
    )

    assert result == Decimal("0")


def test_invalid_date_range():

    try:
        year_fraction(
            date(2026, 4, 11),
            date(2026, 1, 1),
            DayCountConvention.ACT_365_FIXED,
        )
        assert False, "Expected ValueError"

    except ValueError:
        pass


def test_leap_year_date_ranges():
    # 2024 is a leap year (366 actual days), denominator stays fixed at 365 or 360
    assert year_fraction(
        date(2024, 1, 1),
        date(2025, 1, 1),
        DayCountConvention.ACT_365_FIXED,
    ) == Decimal(366) / Decimal(365)

    assert year_fraction(
        date(2024, 1, 1),
        date(2025, 1, 1),
        DayCountConvention.ACT_360,
    ) == Decimal(366) / Decimal(360)

    assert year_fraction(
        date(2024, 2, 1),
        date(2024, 3, 1),
        DayCountConvention.ACT_365_FIXED,
    ) == Decimal(29) / Decimal(365)


def test_unsupported_day_count_convention():
    with pytest.raises(ValueError, match="Unsupported day-count convention"):
        year_fraction(
            date(2024, 1, 1),
            date(2024, 7, 1),
            "30/360",  # type: ignore[arg-type]
        )