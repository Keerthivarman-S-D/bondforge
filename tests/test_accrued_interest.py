from datetime import date
from decimal import Decimal

import pytest

from bondforge.cashflows.generator import generate_cashflows
from bondforge.models.bond import (
    Bond,
    CouponFrequency,
    DayCountConvention,
)
from bondforge.pricing.accrued_interest import (
    calculate_accrued_interest,
    find_coupon_period,
)


def test_find_coupon_period():
    bond = Bond(
        bond_id="TEST001",
        issuer="Test Issuer",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.05"),
        issue_date=date(2024, 1, 1),
        maturity_date=date(2026, 1, 1),
        settlement_date=date(2024, 8, 15),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_365_FIXED,
    )

    previous, next_coupon = find_coupon_period(bond)

    assert previous == date(2024, 7, 1)
    assert next_coupon == date(2025, 1, 1)


def test_calculate_accrued_interest():
    bond = Bond(
        bond_id="TEST002",
        issuer="Test Issuer",
        face_value=Decimal("10000"),
        coupon_rate=Decimal("0.08"),
        issue_date=date(2024, 1, 1),
        maturity_date=date(2025, 1, 1),
        settlement_date=date(2024, 8, 15),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_365_FIXED,
    )

    accrued = calculate_accrued_interest(bond)

    # 2024-07-01 to 2024-08-15 = 45 days under ACT/365F
    expected = Decimal("10000") * Decimal("0.08") * (Decimal("45") / Decimal("365"))

    assert abs(accrued - expected) < Decimal("1e-12")


def test_calculate_accrued_interest_act_360():
    bond = Bond(
        bond_id="TEST002-360",
        issuer="Test Issuer",
        face_value=Decimal("10000"),
        coupon_rate=Decimal("0.08"),
        issue_date=date(2024, 1, 1),
        maturity_date=date(2025, 1, 1),
        settlement_date=date(2024, 8, 15),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_360,
    )

    accrued = calculate_accrued_interest(bond)

    # 45 / 360 * 800 = 100
    expected = Decimal("10000") * Decimal("0.08") * (Decimal("45") / Decimal("360"))
    assert accrued == expected
    assert accrued == Decimal("100")


def test_accrued_interest_leap_year_range():
    # Includes 2024-02-29: 2024-01-01 to 2024-03-01 = 31 + 29 = 60 days
    bond_365 = Bond(
        bond_id="TEST-LEAP-365",
        issuer="Test Issuer",
        face_value=Decimal("10000"),
        coupon_rate=Decimal("0.06"),
        issue_date=date(2024, 1, 1),
        maturity_date=date(2025, 1, 1),
        settlement_date=date(2024, 3, 1),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_365_FIXED,
    )
    bond_360 = Bond(
        bond_id="TEST-LEAP-360",
        issuer="Test Issuer",
        face_value=Decimal("10000"),
        coupon_rate=Decimal("0.06"),
        issue_date=date(2024, 1, 1),
        maturity_date=date(2025, 1, 1),
        settlement_date=date(2024, 3, 1),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_360,
    )

    assert calculate_accrued_interest(bond_365) == Decimal("10000") * Decimal("0.06") * (Decimal("60") / Decimal("365"))
    assert calculate_accrued_interest(bond_360) == Decimal("10000") * Decimal("0.06") * (Decimal("60") / Decimal("360"))


def test_accrued_interest_on_issue_date():
    bond = Bond(
        bond_id="TEST003-ISSUE",
        issuer="Test Issuer",
        face_value=Decimal("10000"),
        coupon_rate=Decimal("0.08"),
        issue_date=date(2024, 1, 1),
        maturity_date=date(2025, 1, 1),
        settlement_date=date(2024, 1, 1),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_365_FIXED,
    )

    assert calculate_accrued_interest(bond) == Decimal("0")


def test_accrued_interest_on_coupon_date():
    bond = Bond(
        bond_id="TEST003",
        issuer="Test Issuer",
        face_value=Decimal("10000"),
        coupon_rate=Decimal("0.08"),
        issue_date=date(2024, 1, 1),
        maturity_date=date(2025, 1, 1),
        settlement_date=date(2024, 7, 1),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_365_FIXED,
    )

    accrued = calculate_accrued_interest(bond)

    assert accrued == Decimal("0")


def test_accrued_plus_remaining_equals_coupon_interest():
    bond = Bond(
        bond_id="TEST004",
        issuer="Test Issuer",
        face_value=Decimal("10000"),
        coupon_rate=Decimal("0.08"),
        issue_date=date(2024, 1, 1),
        maturity_date=date(2025, 1, 1),
        settlement_date=date(2024, 8, 15),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_360,
    )

    accrued = calculate_accrued_interest(bond)
    # Remaining days: 2024-08-15 to 2025-01-01 = 139 days
    remaining = Decimal("10000") * Decimal("0.08") * (Decimal("139") / Decimal("360"))
    full_coupon = generate_cashflows(bond)[0].interest_amount

    assert abs((accrued + remaining) - full_coupon) < Decimal("1e-12")


def test_accrued_interest_unsupported_convention():
    bond = Bond.model_construct(
        bond_id="TEST-ERR",
        issuer="Test Issuer",
        face_value=Decimal("10000"),
        coupon_rate=Decimal("0.08"),
        issue_date=date(2024, 1, 1),
        maturity_date=date(2025, 1, 1),
        settlement_date=date(2024, 8, 15),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        day_count="30/360",
        currency="INR",
    )

    with pytest.raises(ValueError, match="Unsupported day-count convention"):
        calculate_accrued_interest(bond)
