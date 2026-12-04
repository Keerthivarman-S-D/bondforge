from datetime import date
from decimal import Decimal

import pytest

from bondforge.models.bond import Bond, CouponFrequency, DayCountConvention
from bondforge.pricing.bond_pricer import price_bond


def _make_fixed_rate_bond(
    *,
    frequency: CouponFrequency,
    day_count: DayCountConvention = DayCountConvention.ACT_365_FIXED,
    settlement_date: date = date(2024, 8, 15),
    coupon_rate: Decimal = Decimal("0.08"),
) -> Bond:
    return Bond(
        bond_id="INV-BOND-001",
        issuer="Invariant Test Issuer",
        face_value=Decimal("10000"),
        coupon_rate=coupon_rate,
        issue_date=date(2024, 1, 1),
        maturity_date=date(2027, 1, 1),
        settlement_date=settlement_date,
        coupon_frequency=frequency,
        day_count=day_count,
        currency="INR",
    )


@pytest.mark.parametrize("frequency", list(CouponFrequency))
@pytest.mark.parametrize("day_count", list(DayCountConvention))
@pytest.mark.parametrize(
    "annual_yield",
    [
        Decimal("-0.05"),
        Decimal("0"),
        Decimal("0.05"),
        Decimal("0.15"),
    ],
)
def test_dirty_price_is_positive_across_supported_conventions(
    frequency: CouponFrequency,
    day_count: DayCountConvention,
    annual_yield: Decimal,
):
    bond = _make_fixed_rate_bond(frequency=frequency, day_count=day_count)

    dirty_price = price_bond(bond, annual_yield)

    assert isinstance(dirty_price, Decimal)
    assert dirty_price.is_finite()
    assert dirty_price > Decimal("0")


@pytest.mark.parametrize("frequency", list(CouponFrequency))
@pytest.mark.parametrize(
    "settlement_date",
    [
        date(2024, 8, 15),  # Mid-period fractional settlement
        date(2025, 1, 1),   # Exact coupon-date settlement
    ],
)
def test_price_and_yield_move_inversely_for_fixed_rate_bonds(
    frequency: CouponFrequency,
    settlement_date: date,
):
    bond = _make_fixed_rate_bond(
        frequency=frequency,
        settlement_date=settlement_date,
    )
    ordered_yields = [
        Decimal("-0.05"),
        Decimal("0"),
        Decimal("0.03"),
        Decimal("0.08"),
        Decimal("0.15"),
        Decimal("0.30"),
    ]

    prices = [price_bond(bond, annual_yield) for annual_yield in ordered_yields]

    for lower_yield_price, higher_yield_price in zip(prices, prices[1:]):
        assert lower_yield_price > higher_yield_price
