from datetime import date
from decimal import Decimal

from bondforge.models.bond import DayCountConvention


def year_fraction(
    start_date: date,
    end_date: date,
    convention: DayCountConvention,
) -> Decimal:

    if end_date < start_date:
        raise ValueError("End date cannot be before start date")

    actual_days = (end_date - start_date).days

    if convention == DayCountConvention.ACT_365_FIXED:
        denominator = Decimal("365")

    elif convention == DayCountConvention.ACT_360:
        denominator = Decimal("360")

    else:
        raise ValueError(f"Unsupported day-count convention: {convention!r}")

    return Decimal(actual_days) / denominator