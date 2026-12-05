from datetime import date
from decimal import Decimal

import pytest

from bondforge.cashflows.generator import (
    calculate_coupon,
    calculate_interest,
    generate_cashflows,
)
from bondforge.models.bond import (
    Bond,
    CouponFrequency,
    DayCountConvention,
)


def test_generate_cashflows():

    bond = Bond(
        bond_id="BOND-001",
        issuer="ABC Corporation",
        face_value=Decimal("10000"),
        coupon_rate=Decimal("0.08"),
        issue_date=date(2026, 1, 1),
        maturity_date=date(2029, 1, 1),
        settlement_date=date(2026, 1, 1),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_365_FIXED,
    )

    cashflows = generate_cashflows(bond)

    assert len(cashflows) == 6

    # 2026-01-01 to 2026-07-01 has 181 actual days under ACT/365F
    expected_first = Decimal("10000") * Decimal("0.08") * (Decimal("181") / Decimal("365"))
    assert cashflows[0].interest_amount == expected_first

    # 2028-07-01 to 2029-01-01 has 184 actual days under ACT/365F
    expected_last_interest = Decimal("10000") * Decimal("0.08") * (Decimal("184") / Decimal("365"))
    assert cashflows[-1].interest_amount == expected_last_interest
    assert cashflows[-1].principal_amount == Decimal("10000")
    assert cashflows[-1].total_amount == Decimal("10000") + expected_last_interest


def test_generate_cashflows_act_360_differs_from_act_365f():
    common = dict(
        bond_id="BOND-002",
        issuer="ABC Corporation",
        face_value=Decimal("10000"),
        coupon_rate=Decimal("0.08"),
        issue_date=date(2026, 1, 1),
        maturity_date=date(2027, 1, 1),
        settlement_date=date(2026, 1, 1),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
    )
    bond_365 = Bond(**common, day_count=DayCountConvention.ACT_365_FIXED)
    bond_360 = Bond(**common, day_count=DayCountConvention.ACT_360)

    cf_365 = generate_cashflows(bond_365)
    cf_360 = generate_cashflows(bond_360)

    assert cf_365[0].interest_amount == Decimal("10000") * Decimal("0.08") * (Decimal("181") / Decimal("365"))
    assert cf_360[0].interest_amount == Decimal("10000") * Decimal("0.08") * (Decimal("181") / Decimal("360"))
    assert cf_360[0].interest_amount > cf_365[0].interest_amount


def test_generate_cashflows_leap_year():
    # 2024 is a leap year: H1 = 182 days, H2 = 184 days, full year = 366 days
    annual_365 = Bond(
        bond_id="BOND-LEAP-365",
        issuer="ABC Corporation",
        face_value=Decimal("10000"),
        coupon_rate=Decimal("0.10"),
        issue_date=date(2024, 1, 1),
        maturity_date=date(2025, 1, 1),
        settlement_date=date(2024, 1, 1),
        coupon_frequency=CouponFrequency.ANNUAL,
        day_count=DayCountConvention.ACT_365_FIXED,
    )
    annual_360 = Bond(
        bond_id="BOND-LEAP-360",
        issuer="ABC Corporation",
        face_value=Decimal("10000"),
        coupon_rate=Decimal("0.10"),
        issue_date=date(2024, 1, 1),
        maturity_date=date(2025, 1, 1),
        settlement_date=date(2024, 1, 1),
        coupon_frequency=CouponFrequency.ANNUAL,
        day_count=DayCountConvention.ACT_360,
    )

    cf_365 = generate_cashflows(annual_365)
    cf_360 = generate_cashflows(annual_360)

    assert cf_365[0].interest_amount == Decimal("10000") * Decimal("0.10") * (Decimal("366") / Decimal("365"))
    assert cf_360[0].interest_amount == Decimal("10000") * Decimal("0.10") * (Decimal("366") / Decimal("360"))


def test_generate_cashflows_preserves_period_start_after_settlement():
    # Settlement on 2024-08-15 skips 2024-07-01 coupon,
    # next coupon (2025-01-01) must accrue from 2024-07-01 (184 days), not issue_date
    bond = Bond(
        bond_id="BOND-MID",
        issuer="ABC Corporation",
        face_value=Decimal("10000"),
        coupon_rate=Decimal("0.08"),
        issue_date=date(2024, 1, 1),
        maturity_date=date(2025, 1, 1),
        settlement_date=date(2024, 8, 15),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_365_FIXED,
    )

    cashflows = generate_cashflows(bond)
    assert len(cashflows) == 1
    assert cashflows[0].payment_date == date(2025, 1, 1)
    assert cashflows[0].interest_amount == Decimal("10000") * Decimal("0.08") * (Decimal("184") / Decimal("365"))


def test_generate_cashflows_unsupported_day_count_raises():
    bond = Bond.model_construct(
        bond_id="BOND-ERR",
        issuer="ABC Corporation",
        face_value=Decimal("10000"),
        coupon_rate=Decimal("0.08"),
        issue_date=date(2024, 1, 1),
        maturity_date=date(2025, 1, 1),
        settlement_date=date(2024, 1, 1),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        day_count="30/360",
        currency="INR",
    )
    with pytest.raises(ValueError, match="Unsupported day-count convention"):
        generate_cashflows(bond)


def test_calculate_interest_validation():
    with pytest.raises(ValueError, match="face_value"):
        calculate_interest(
            Decimal("0"),
            Decimal("0.08"),
            date(2024, 1, 1),
            date(2024, 7, 1),
            DayCountConvention.ACT_365_FIXED,
        )

    with pytest.raises(ValueError, match="coupon_rate"):
        calculate_interest(
            Decimal("10000"),
            Decimal("-0.01"),
            date(2024, 1, 1),
            date(2024, 7, 1),
            DayCountConvention.ACT_365_FIXED,
        )


def test_calculate_coupon_validation():
    assert calculate_coupon(
        Decimal("10000"),
        Decimal("0.08"),
        CouponFrequency.SEMIANNUAL,
    ) == Decimal("400")

    for bad_face in (10000.0, Decimal("0"), Decimal("-100"), Decimal("NaN")):
        with pytest.raises(ValueError, match="face_value"):
            calculate_coupon(bad_face, Decimal("0.08"), CouponFrequency.SEMIANNUAL)  # type: ignore[arg-type]

    for bad_rate in (0.08, Decimal("-0.01"), Decimal("Infinity")):
        with pytest.raises(ValueError, match="coupon_rate"):
            calculate_coupon(Decimal("10000"), bad_rate, CouponFrequency.SEMIANNUAL)  # type: ignore[arg-type]