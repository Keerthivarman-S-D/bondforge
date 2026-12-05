
from decimal import Decimal

import pytest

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


@pytest.mark.parametrize("bad_type", [100.0, True, "100"])
def test_price_conventions_reject_non_decimal_inputs(bad_type):
    with pytest.raises(TypeError):
        calculate_dirty_price(bad_type, Decimal("10"))
    with pytest.raises(TypeError):
        calculate_dirty_price(Decimal("100"), bad_type)
    with pytest.raises(TypeError):
        calculate_clean_price(bad_type, Decimal("10"))
    with pytest.raises(TypeError):
        calculate_clean_price(Decimal("100"), bad_type)


@pytest.mark.parametrize("non_finite", [Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")])
def test_price_conventions_reject_non_finite_decimals(non_finite: Decimal):
    with pytest.raises(ValueError):
        calculate_dirty_price(non_finite, Decimal("10"))
    with pytest.raises(ValueError):
        calculate_dirty_price(Decimal("100"), non_finite)
    with pytest.raises(ValueError):
        calculate_clean_price(non_finite, Decimal("10"))
    with pytest.raises(ValueError):
        calculate_clean_price(Decimal("100"), non_finite)
