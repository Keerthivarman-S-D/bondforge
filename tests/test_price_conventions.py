
from decimal import Decimal

from bondforge.pricing.price_conventions import (
    calculate_clean_price,
    calculate_dirty_price,
)


def test_dirty_price():
    clean = Decimal("10000")
    accrued = Decimal("100")

    dirty = calculate_dirty_price(clean, accrued)

    assert dirty == Decimal("10100")


def test_clean_price():
    dirty = Decimal("10100")
    accrued = Decimal("100")

    clean = calculate_clean_price(dirty, accrued)

    assert clean == Decimal("10000")


def test_price_round_trip():
    clean = Decimal("10000")
    accrued = Decimal("97.83")

    dirty = calculate_dirty_price(clean, accrued)
    recovered_clean = calculate_clean_price(dirty, accrued)

    assert recovered_clean == clean
