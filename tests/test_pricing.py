from datetime import date, timedelta
from decimal import Decimal

import pytest
from pydantic import ValidationError

from bondforge.cashflows.generator import generate_cashflows
from bondforge.models.bond import (
    Bond,
    CouponFrequency,
    DayCountConvention,
)
from bondforge.pricing.bond_pricer import price_bond


def _make_bond(
    *,
    issue_date: date = date(2024, 1, 1),
    maturity_date: date = date(2025, 1, 1),
    settlement_date: date = date(2024, 1, 1),
    coupon_frequency: CouponFrequency = CouponFrequency.SEMIANNUAL,
    coupon_rate: Decimal = Decimal("0.08"),
    face_value: Decimal = Decimal("10000"),
    day_count: DayCountConvention = DayCountConvention.ACT_365_FIXED,
) -> Bond:
    return Bond(
        bond_id="BOND-001",
        issuer="ABC Corporation",
        face_value=face_value,
        coupon_rate=coupon_rate,
        issue_date=issue_date,
        maturity_date=maturity_date,
        settlement_date=settlement_date,
        coupon_frequency=coupon_frequency,
        day_count=day_count,
    )


def _act_coupon(
    days: int,
    denominator: int = 365,
    face_value: Decimal = Decimal("10000"),
    coupon_rate: Decimal = Decimal("0.08"),
) -> Decimal:
    return face_value * coupon_rate * (Decimal(days) / Decimal(denominator))


def test_generate_cashflows():

    bond = Bond(
        bond_id="BOND-001",
        issuer="ABC Corporation",
        face_value=Decimal("10000"),
        coupon_rate=Decimal("0.08"),
        issue_date=date(2024, 1, 1),
        maturity_date=date(2025, 1, 1),
        settlement_date=date(2024, 1, 1),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_365_FIXED,
    )

    price = price_bond(bond, Decimal("0.10"))

    # 2024-01-01 to 2024-07-01 = 182 days (2024 leap year); 2024-07-01 to 2025-01-01 = 184 days
    c1 = _act_coupon(182)
    c2 = _act_coupon(184)
    expected_price = (
        c1 / Decimal("1.05")
        + (Decimal("10000") + c2) / Decimal("1.05") ** 2
    )

    assert abs(price - expected_price) < Decimal("0.001")


def test_coupon_date_pricing_consistency():
    c1 = _act_coupon(182)
    c2 = _act_coupon(184)

    bond_on_issue = _make_bond(settlement_date=date(2024, 1, 1))
    price_on_issue = price_bond(bond_on_issue, Decimal("0.10"))
    expected_on_issue = (
        c1 / Decimal("1.05")
        + (Decimal("10000") + c2) / (Decimal("1.05") ** 2)
    )
    assert price_on_issue == expected_on_issue

    bond_on_coupon = _make_bond(settlement_date=date(2024, 7, 1))
    price_on_coupon = price_bond(bond_on_coupon, Decimal("0.10"))
    expected_on_coupon = (Decimal("10000") + c2) / Decimal("1.05")
    assert price_on_coupon == expected_on_coupon


def test_settlement_on_coupon_date_par_bond():
    bond = _make_bond(
        issue_date=date(2024, 1, 1),
        maturity_date=date(2026, 1, 1),
        settlement_date=date(2024, 7, 1),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        coupon_rate=Decimal("0.08"),
    )

    price = price_bond(bond, Decimal("0.08"))
    c1 = _act_coupon(184)  # 2024-07-01 to 2025-01-01
    c2 = _act_coupon(181)  # 2025-01-01 to 2025-07-01
    c3 = _act_coupon(184)  # 2025-07-01 to 2026-01-01
    expected = (
        c1 / Decimal("1.04")
        + c2 / (Decimal("1.04") ** 2)
        + (Decimal("10000") + c3) / (Decimal("1.04") ** 3)
    )
    assert abs(price - expected) < Decimal("1e-12")


def test_settlement_between_coupon_dates_single_remaining_period():
    # Previous coupon: 2024-07-01, next coupon: 2025-01-01 (184 days)
    # Settlement: 2024-08-15 -> remaining_days = 139, fraction = 139 / 184
    bond = _make_bond(
        issue_date=date(2024, 1, 1),
        maturity_date=date(2025, 1, 1),
        settlement_date=date(2024, 8, 15),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        coupon_rate=Decimal("0.08"),
    )

    price = price_bond(bond, Decimal("0.10"))
    remaining_fraction = Decimal("139") / Decimal("184")
    final_cf = Decimal("10000") + _act_coupon(184)
    expected = final_cf / (Decimal("1.05") ** remaining_fraction)

    assert abs(price - expected) < Decimal("1e-12")
    # Must be strictly higher than full-period discounted price
    assert price > final_cf / Decimal("1.05")


def test_settlement_between_coupon_dates_multiple_remaining_periods():
    # Previous coupon: 2024-07-01, next coupon: 2025-01-01 (184 days)
    # Remaining coupons: 184 days, 181 days, 184 days
    bond = _make_bond(
        issue_date=date(2024, 1, 1),
        maturity_date=date(2026, 1, 1),
        settlement_date=date(2024, 8, 15),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        coupon_rate=Decimal("0.08"),
    )

    price = price_bond(bond, Decimal("0.10"))
    remaining_fraction = Decimal("139") / Decimal("184")
    base = Decimal("1.05")
    expected = (
        _act_coupon(184) / (base ** remaining_fraction)
        + _act_coupon(181) / (base ** (remaining_fraction + Decimal("1")))
        + (Decimal("10000") + _act_coupon(184)) / (base ** (remaining_fraction + Decimal("2")))
    )

    assert abs(price - expected) < Decimal("1e-12")


@pytest.mark.parametrize(
    ("frequency", "payments_per_year", "settlement_date", "prev_coupon", "next_coupon", "period_days"),
    [
        (
            CouponFrequency.ANNUAL,
            1,
            date(2024, 4, 1),
            date(2024, 1, 1),
            date(2025, 1, 1),
            [366],
        ),
        (
            CouponFrequency.SEMIANNUAL,
            2,
            date(2024, 4, 1),
            date(2024, 1, 1),
            date(2024, 7, 1),
            [182, 184],
        ),
        (
            CouponFrequency.QUARTERLY,
            4,
            date(2024, 2, 15),
            date(2024, 1, 1),
            date(2024, 4, 1),
            [91, 91, 92, 92],
        ),
        (
            CouponFrequency.MONTHLY,
            12,
            date(2024, 1, 16),
            date(2024, 1, 1),
            date(2024, 2, 1),
            [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31],
        ),
    ],
)
def test_different_coupon_frequencies_fractional_and_coupon_dates(
    frequency: CouponFrequency,
    payments_per_year: int,
    settlement_date: date,
    prev_coupon: date,
    next_coupon: date,
    period_days: list[int],
):
    annual_yield = Decimal("0.12")
    coupon_rate = Decimal("0.12")

    # Coupon-date pricing across all frequencies using independent ACT/365F period days
    issue_bond = _make_bond(
        issue_date=date(2024, 1, 1),
        maturity_date=date(2025, 1, 1),
        settlement_date=date(2024, 1, 1),
        coupon_frequency=frequency,
        coupon_rate=coupon_rate,
    )
    coupon_date_base = Decimal("1") + annual_yield / Decimal(payments_per_year)
    expected_on_issue = sum(
        (
            _act_coupon(days, 365, Decimal("10000"), coupon_rate)
            + (Decimal("10000") if idx == len(period_days) - 1 else Decimal("0"))
        )
        / (coupon_date_base ** Decimal(idx + 1))
        for idx, days in enumerate(period_days)
    )
    assert abs(price_bond(issue_bond, annual_yield) - expected_on_issue) < Decimal("1e-12")

    # Fractional settlement pricing across all frequencies
    frac_bond = _make_bond(
        issue_date=date(2024, 1, 1),
        maturity_date=date(2025, 1, 1),
        settlement_date=settlement_date,
        coupon_frequency=frequency,
        coupon_rate=coupon_rate,
    )
    price = price_bond(frac_bond, Decimal("0.08"))

    periodic_yield = Decimal("0.08") / Decimal(payments_per_year)
    base = Decimal("1") + periodic_yield
    remaining_fraction = Decimal((next_coupon - settlement_date).days) / Decimal(
        (next_coupon - prev_coupon).days
    )
    expected = sum(
        (
            _act_coupon(days, 365, Decimal("10000"), coupon_rate)
            + (Decimal("10000") if idx == len(period_days) - 1 else Decimal("0"))
        )
        / (base ** (remaining_fraction + Decimal(idx)))
        for idx, days in enumerate(period_days)
    )

    assert abs(price - expected) < Decimal("1e-12")


def test_pricing_differs_between_act_365f_and_act_360():
    bond_365 = _make_bond(
        settlement_date=date(2024, 8, 15),
        day_count=DayCountConvention.ACT_365_FIXED,
    )
    bond_360 = _make_bond(
        settlement_date=date(2024, 8, 15),
        day_count=DayCountConvention.ACT_360,
    )

    price_365 = price_bond(bond_365, Decimal("0.10"))
    price_360 = price_bond(bond_360, Decimal("0.10"))

    assert price_360 > price_365


def test_zero_yield_returns_undiscounted_sum():
    bond = _make_bond(
        issue_date=date(2024, 1, 1),
        maturity_date=date(2026, 1, 1),
        settlement_date=date(2024, 8, 15),
    )

    price = price_bond(bond, Decimal("0"))
    expected = sum(cf.total_amount for cf in generate_cashflows(bond))
    assert price == expected


def test_maturity_and_settlement_boundary_conditions():
    # One day before maturity
    near_maturity = _make_bond(
        issue_date=date(2024, 1, 1),
        maturity_date=date(2025, 1, 1),
        settlement_date=date(2024, 12, 31),
    )
    price = price_bond(near_maturity, Decimal("0.10"))
    remaining_fraction = Decimal("1") / Decimal("184")
    final_cf = Decimal("10000") + _act_coupon(184)
    expected = final_cf / (Decimal("1.05") ** remaining_fraction)
    assert abs(price - expected) < Decimal("1e-12")
    assert price < final_cf

    # Settlement on maturity is rejected by Bond validation
    with pytest.raises(ValidationError):
        _make_bond(settlement_date=date(2025, 1, 1))

    # Even if validation is bypassed, pricer rejects settlement >= maturity
    unvalidated_at_maturity = Bond.model_construct(
        bond_id="BOND-ERR",
        issuer="ABC Corporation",
        face_value=Decimal("10000"),
        coupon_rate=Decimal("0.08"),
        issue_date=date(2024, 1, 1),
        maturity_date=date(2025, 1, 1),
        settlement_date=date(2025, 1, 1),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_365_FIXED,
        currency="INR",
    )
    with pytest.raises(ValueError):
        price_bond(unvalidated_at_maturity, Decimal("0.10"))

    # Settlement before issue date bypassed
    unvalidated_before_issue = Bond.model_construct(
        bond_id="BOND-ERR",
        issuer="ABC Corporation",
        face_value=Decimal("10000"),
        coupon_rate=Decimal("0.08"),
        issue_date=date(2024, 1, 1),
        maturity_date=date(2025, 1, 1),
        settlement_date=date(2023, 12, 31),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_365_FIXED,
        currency="INR",
    )
    with pytest.raises(ValueError):
        price_bond(unvalidated_before_issue, Decimal("0.10"))


@pytest.mark.parametrize(
    "bad_yield",
    [
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
        Decimal("-2.0"),  # periodic_yield == -1.0 -> 1 + periodic_yield == 0
        Decimal("-2.5"),  # periodic_yield < -1.0 -> 1 + periodic_yield < 0
    ],
)
def test_invalid_yield_inputs_raise_value_error(bad_yield: Decimal):
    bond = _make_bond(settlement_date=date(2024, 8, 15))
    with pytest.raises(ValueError):
        price_bond(bond, bad_yield)


def test_non_decimal_yield_raises_type_error():
    bond = _make_bond(settlement_date=date(2024, 8, 15))
    with pytest.raises(TypeError):
        price_bond(bond, 0.10)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Bond"):
        price_bond("not-a-bond", Decimal("0.10"))  # type: ignore[arg-type]


def test_unsupported_coupon_frequency_raises_value_error():
    bond = Bond.model_construct(
        bond_id="BOND-ERR",
        issuer="ABC Corporation",
        face_value=Decimal("10000"),
        coupon_rate=Decimal("0.08"),
        issue_date=date(2024, 1, 1),
        maturity_date=date(2025, 1, 1),
        settlement_date=date(2024, 8, 15),
        coupon_frequency="weekly",
        day_count=DayCountConvention.ACT_365_FIXED,
        currency="INR",
    )
    with pytest.raises(ValueError, match="Unsupported coupon frequency"):
        price_bond(bond, Decimal("0.10"))
