from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from bondforge.cashflows.generator import generate_cashflows
from bondforge.conventions.calendars import (
    BusinessDayConvention,
    HolidayCalendar,
    adjust_business_day,
    is_business_day,
)
from bondforge.models.bond import (
    Bond,
    CouponFrequency,
    DayCountConvention,
    StubConvention,
)
from bondforge.pricing.accrued_interest import (
    calculate_accrued_interest,
    find_coupon_period,
)
from bondforge.pricing.bond_pricer import price_bond
from bondforge.schedule.generator import (
    SchedulePeriod,
    generate_coupon_dates,
    generate_schedule,
)


def _make_bond(**overrides) -> Bond:
    params = dict(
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
    params.update(overrides)
    return Bond(**params)


def test_semiannual_schedule():

    bond = _make_bond()

    dates = generate_coupon_dates(bond)

    expected = [
        date(2026, 7, 1),
        date(2027, 1, 1),
        date(2027, 7, 1),
        date(2028, 1, 1),
        date(2028, 7, 1),
        date(2029, 1, 1),
    ]

    assert dates == expected


def test_eom_schedule_generation():
    bond = _make_bond(
        issue_date=date(2023, 8, 31),
        maturity_date=date(2025, 2, 28),
        settlement_date=date(2023, 8, 31),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        end_of_month=True,
    )

    dates = generate_coupon_dates(bond)
    assert dates == [
        date(2024, 2, 29),
        date(2024, 8, 31),
        date(2025, 2, 28),
    ]


def test_non_eom_schedule_generation():
    bond = _make_bond(
        issue_date=date(2023, 8, 28),
        maturity_date=date(2025, 2, 28),
        settlement_date=date(2023, 8, 28),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        end_of_month=False,
    )

    dates = generate_coupon_dates(bond)
    assert dates == [
        date(2024, 2, 28),
        date(2024, 8, 28),
        date(2025, 2, 28),
    ]

    # Apr 30 with end_of_month=False keeps the 30th in Jan instead of Jan 31
    quarterly_non_eom = _make_bond(
        issue_date=date(2024, 1, 30),
        maturity_date=date(2024, 4, 30),
        settlement_date=date(2024, 1, 30),
        coupon_frequency=CouponFrequency.QUARTERLY,
        end_of_month=False,
    )
    assert generate_coupon_dates(quarterly_non_eom) == [date(2024, 4, 30)]

    quarterly_eom = _make_bond(
        issue_date=date(2024, 1, 31),
        maturity_date=date(2024, 4, 30),
        settlement_date=date(2024, 1, 31),
        coupon_frequency=CouponFrequency.QUARTERLY,
        end_of_month=True,
    )
    assert generate_coupon_dates(quarterly_eom) == [date(2024, 4, 30)]


def test_unaligned_dates_without_stub_convention_raises():
    bond = _make_bond(
        issue_date=date(2024, 4, 1),
        maturity_date=date(2025, 7, 1),
        settlement_date=date(2024, 4, 1),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
    )
    with pytest.raises(ValueError, match="stub_convention"):
        generate_schedule(bond)


def test_short_first_stub():
    bond = _make_bond(
        issue_date=date(2024, 4, 1),
        maturity_date=date(2025, 7, 1),
        settlement_date=date(2024, 4, 1),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        stub_convention=StubConvention.SHORT_FIRST,
    )

    schedule = generate_schedule(bond)
    assert schedule == [
        SchedulePeriod(
            accrual_start=date(2024, 4, 1),
            accrual_end=date(2024, 7, 1),
            payment_date=date(2024, 7, 1),
            is_stub=True,
        ),
        SchedulePeriod(
            accrual_start=date(2024, 7, 1),
            accrual_end=date(2025, 1, 1),
            payment_date=date(2025, 1, 1),
            is_stub=False,
        ),
        SchedulePeriod(
            accrual_start=date(2025, 1, 1),
            accrual_end=date(2025, 7, 1),
            payment_date=date(2025, 7, 1),
            is_stub=False,
        ),
    ]


def test_long_first_stub():
    bond = _make_bond(
        issue_date=date(2024, 4, 1),
        maturity_date=date(2025, 7, 1),
        settlement_date=date(2024, 4, 1),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        stub_convention=StubConvention.LONG_FIRST,
    )

    schedule = generate_schedule(bond)
    assert schedule == [
        SchedulePeriod(
            accrual_start=date(2024, 4, 1),
            accrual_end=date(2025, 1, 1),
            payment_date=date(2025, 1, 1),
            is_stub=True,
        ),
        SchedulePeriod(
            accrual_start=date(2025, 1, 1),
            accrual_end=date(2025, 7, 1),
            payment_date=date(2025, 7, 1),
            is_stub=False,
        ),
    ]

    # Long first stub is rejected when total tenor is shorter than 1 period
    short_tenor = _make_bond(
        issue_date=date(2024, 9, 1),
        maturity_date=date(2025, 1, 1),
        settlement_date=date(2024, 9, 1),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        stub_convention=StubConvention.LONG_FIRST,
    )
    with pytest.raises(ValueError, match="long first stub"):
        generate_schedule(short_tenor)


def test_short_final_stub_and_long_final_stub():
    bond_short = _make_bond(
        issue_date=date(2024, 1, 1),
        maturity_date=date(2025, 4, 1),
        settlement_date=date(2024, 1, 1),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        stub_convention=StubConvention.SHORT_FINAL,
    )
    assert generate_schedule(bond_short) == [
        SchedulePeriod(
            accrual_start=date(2024, 1, 1),
            accrual_end=date(2024, 7, 1),
            payment_date=date(2024, 7, 1),
            is_stub=False,
        ),
        SchedulePeriod(
            accrual_start=date(2024, 7, 1),
            accrual_end=date(2025, 1, 1),
            payment_date=date(2025, 1, 1),
            is_stub=False,
        ),
        SchedulePeriod(
            accrual_start=date(2025, 1, 1),
            accrual_end=date(2025, 4, 1),
            payment_date=date(2025, 4, 1),
            is_stub=True,
        ),
    ]

    bond_long = _make_bond(
        issue_date=date(2024, 1, 1),
        maturity_date=date(2025, 4, 1),
        settlement_date=date(2024, 1, 1),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        stub_convention=StubConvention.LONG_FINAL,
    )
    assert generate_schedule(bond_long) == [
        SchedulePeriod(
            accrual_start=date(2024, 1, 1),
            accrual_end=date(2024, 7, 1),
            payment_date=date(2024, 7, 1),
            is_stub=False,
        ),
        SchedulePeriod(
            accrual_start=date(2024, 7, 1),
            accrual_end=date(2025, 4, 1),
            payment_date=date(2025, 4, 1),
            is_stub=True,
        ),
    ]


def test_business_day_conventions_and_weekend_handling():
    # 2024-06-01 is Saturday, 2024-08-31 is Saturday (month-end)
    assert not is_business_day(date(2024, 6, 1))
    assert is_business_day(date(2024, 6, 3))

    # Following
    assert adjust_business_day(date(2024, 6, 1), BusinessDayConvention.FOLLOWING) == date(2024, 6, 3)
    assert adjust_business_day(date(2024, 8, 31), BusinessDayConvention.FOLLOWING) == date(2024, 9, 2)

    # Modified Following (same month moves forward; month-boundary rolls back)
    assert adjust_business_day(date(2024, 6, 1), BusinessDayConvention.MODIFIED_FOLLOWING) == date(2024, 6, 3)
    assert adjust_business_day(date(2024, 8, 31), BusinessDayConvention.MODIFIED_FOLLOWING) == date(2024, 8, 30)

    # Preceding
    assert adjust_business_day(date(2024, 6, 1), BusinessDayConvention.PRECEDING) == date(2024, 5, 31)
    assert adjust_business_day(date(2024, 12, 1), BusinessDayConvention.PRECEDING) == date(2024, 11, 29)


def test_configured_holiday_calendar():
    # 2024-07-01 is Monday; 2024-07-31 is Wednesday (month-end)
    calendar = HolidayCalendar(
        name="CUSTOM",
        holidays=frozenset({date(2024, 7, 1), date(2024, 7, 31)}),
    )

    assert not is_business_day(date(2024, 7, 1), calendar)
    assert adjust_business_day(date(2024, 7, 1), BusinessDayConvention.FOLLOWING, calendar) == date(2024, 7, 2)
    assert adjust_business_day(date(2024, 7, 1), BusinessDayConvention.PRECEDING, calendar) == date(2024, 6, 28)
    assert adjust_business_day(date(2024, 7, 31), BusinessDayConvention.MODIFIED_FOLLOWING, calendar) == date(2024, 7, 30)

    with pytest.raises(ValueError, match="weekend_days"):
        HolidayCalendar(weekend_days=frozenset({0, 1, 2, 3, 4, 5, 6}))


def test_accrual_dates_unchanged_when_payment_dates_adjusted():
    # 2024-12-01 and 2025-06-01 are Sundays; 2024-08-31 is Saturday (with quarterly or EOM)
    calendar = HolidayCalendar(
        name="TEST-HOLIDAYS",
        holidays=frozenset({date(2024, 12, 2)}),  # Monday after Sunday 2024-12-01
    )
    bond = _make_bond(
        issue_date=date(2024, 6, 1),
        maturity_date=date(2025, 6, 1),
        settlement_date=date(2024, 6, 1),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_365_FIXED,
        business_day_convention=BusinessDayConvention.FOLLOWING,
        holiday_calendar=calendar,
    )

    schedule = generate_schedule(bond)
    assert schedule == [
        SchedulePeriod(
            accrual_start=date(2024, 6, 1),
            accrual_end=date(2024, 12, 1),
            payment_date=date(2024, 12, 3),  # 12-01 Sun -> 12-02 Holiday -> 12-03 Tue
            is_stub=False,
        ),
        SchedulePeriod(
            accrual_start=date(2024, 12, 1),
            accrual_end=date(2025, 6, 1),
            payment_date=date(2025, 6, 2),  # 06-01 Sun -> 06-02 Mon
            is_stub=False,
        ),
    ]

    cashflows = generate_cashflows(bond)
    # Payment dates are adjusted
    assert [cf.payment_date for cf in cashflows] == [date(2024, 12, 3), date(2025, 6, 2)]
    # Interest uses contractual accrual dates: 183 days (Jun 1 -> Dec 1), 182 days (Dec 1 -> Jun 1)
    assert cashflows[0].interest_amount == Decimal("10000") * Decimal("0.08") * (Decimal("183") / Decimal("365"))
    assert cashflows[1].interest_amount == Decimal("10000") * Decimal("0.08") * (Decimal("182") / Decimal("365"))
    # Maturity principal is still paid even though payment_date != maturity_date
    assert cashflows[1].principal_amount == Decimal("10000")


def test_day_count_and_pricing_compatible_with_advanced_schedules():
    # Modified following across month boundary on EOM schedule + short first stub
    bond = _make_bond(
        issue_date=date(2024, 4, 15),
        maturity_date=date(2025, 2, 28),
        settlement_date=date(2024, 10, 15),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_360,
        end_of_month=True,
        stub_convention=StubConvention.SHORT_FIRST,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
    )

    # First period: 2024-04-15 -> 2024-08-31 (Sat -> 2024-08-30 Fri under Mod Following)
    # Second period: 2024-08-31 -> 2025-02-28 (Fri -> 2025-02-28)
    schedule = generate_schedule(bond)
    assert schedule[0].is_stub is True
    assert schedule[0].accrual_end == date(2024, 8, 31)
    assert schedule[0].payment_date == date(2024, 8, 30)

    # Settlement 2024-10-15 falls in contractual period [2024-08-31, 2025-02-28] (181 days)
    prev_coupon, next_coupon = find_coupon_period(bond)
    assert (prev_coupon, next_coupon) == (date(2024, 8, 31), date(2025, 2, 28))

    # Elapsed: 2024-08-31 to 2024-10-15 = 45 days under ACT/360
    accrued = calculate_accrued_interest(bond)
    assert accrued == Decimal("10000") * Decimal("0.08") * (Decimal("45") / Decimal("360"))

    # Fractional pricing uses remaining 136 / 181 of final period
    price = price_bond(bond, Decimal("0.10"))
    final_cf = Decimal("10000") + Decimal("10000") * Decimal("0.08") * (Decimal("181") / Decimal("360"))
    expected_price = final_cf / (Decimal("1.05") ** (Decimal("136") / Decimal("181")))
    assert abs(price - expected_price) < Decimal("1e-12")


def test_audit_settlement_around_adjusted_payment_date():
    # Contractual coupon 2024-12-01 (Sun) + holiday 2024-12-02 (Mon) -> payment 2024-12-03 (Tue)
    # Maturity 2025-06-01 (Sun) -> payment 2025-06-02 (Mon)
    calendar = HolidayCalendar(name="AUDIT", holidays=frozenset({date(2024, 12, 2)}))
    base_params = dict(
        issue_date=date(2024, 6, 1),
        maturity_date=date(2025, 6, 1),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_365_FIXED,
        business_day_convention=BusinessDayConvention.FOLLOWING,
        holiday_calendar=calendar,
    )

    # 1. Before contractual coupon date (2024-11-30): coupon remains in future cash flows
    b_before = _make_bond(settlement_date=date(2024, 11, 30), **base_params)
    assert find_coupon_period(b_before) == (date(2024, 6, 1), date(2024, 12, 1))
    assert [cf.payment_date for cf in generate_cashflows(b_before)] == [
        date(2024, 12, 3),
        date(2025, 6, 2),
    ]
    assert calculate_accrued_interest(b_before) == (
        Decimal("10000") * Decimal("0.08") * (Decimal("182") / Decimal("365"))
    )

    # 2. On contractual coupon date (2024-12-01): rolls to period 2, accrued == 0
    b_on_contractual = _make_bond(settlement_date=date(2024, 12, 1), **base_params)
    assert find_coupon_period(b_on_contractual) == (date(2024, 12, 1), date(2025, 6, 1))
    assert [cf.payment_date for cf in generate_cashflows(b_on_contractual)] == [
        date(2025, 6, 2)
    ]
    assert calculate_accrued_interest(b_on_contractual) == Decimal("0")

    # 3. Between contractual (12-01) and adjusted payment (12-03): 2024-12-02
    b_between = _make_bond(settlement_date=date(2024, 12, 2), **base_params)
    assert find_coupon_period(b_between) == (date(2024, 12, 1), date(2025, 6, 1))
    assert [cf.payment_date for cf in generate_cashflows(b_between)] == [date(2025, 6, 2)]
    assert calculate_accrued_interest(b_between) == (
        Decimal("10000") * Decimal("0.08") * (Decimal("1") / Decimal("365"))
    )

    # 4. On adjusted payment date (2024-12-03)
    b_on_adjusted = _make_bond(settlement_date=date(2024, 12, 3), **base_params)
    assert find_coupon_period(b_on_adjusted) == (date(2024, 12, 1), date(2025, 6, 1))
    assert [cf.payment_date for cf in generate_cashflows(b_on_adjusted)] == [
        date(2025, 6, 2)
    ]
    assert calculate_accrued_interest(b_on_adjusted) == (
        Decimal("10000") * Decimal("0.08") * (Decimal("2") / Decimal("365"))
    )

    # 5. After adjusted payment date (2024-12-04)
    b_after = _make_bond(settlement_date=date(2024, 12, 4), **base_params)
    assert find_coupon_period(b_after) == (date(2024, 12, 1), date(2025, 6, 1))
    assert [cf.payment_date for cf in generate_cashflows(b_after)] == [date(2025, 6, 2)]
    assert calculate_accrued_interest(b_after) == (
        Decimal("10000") * Decimal("0.08") * (Decimal("3") / Decimal("365"))
    )


def test_audit_settlement_outside_contractual_boundaries():
    # Settlement on contractual maturity (even before FOLLOWING-adjusted final payment)
    with pytest.raises(ValidationError):
        _make_bond(
            issue_date=date(2024, 6, 1),
            maturity_date=date(2025, 6, 1),
            settlement_date=date(2025, 6, 1),
            business_day_convention=BusinessDayConvention.FOLLOWING,
        )

    # Settlement before issue_date
    with pytest.raises(ValidationError):
        _make_bond(
            issue_date=date(2024, 6, 1),
            maturity_date=date(2025, 6, 1),
            settlement_date=date(2024, 5, 31),
        )

    # Unvalidated Bond outside contractual boundaries
    at_maturity = Bond.model_construct(
        bond_id="AUDIT-MAT",
        issuer="ABC",
        face_value=Decimal("10000"),
        coupon_rate=Decimal("0.08"),
        issue_date=date(2024, 6, 1),
        maturity_date=date(2025, 6, 1),
        settlement_date=date(2025, 6, 1),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_365_FIXED,
        currency="INR",
        end_of_month=False,
        stub_convention=StubConvention.NONE,
        business_day_convention=BusinessDayConvention.FOLLOWING,
        holiday_calendar=None,
    )
    with pytest.raises(ValueError, match="Unable to find coupon period"):
        find_coupon_period(at_maturity)
    with pytest.raises(ValueError, match="Unable to find coupon period"):
        calculate_accrued_interest(at_maturity)
    assert generate_cashflows(at_maturity) == []

    before_issue = at_maturity.model_copy(update={"settlement_date": date(2024, 5, 31)})
    with pytest.raises(ValueError, match="Unable to find coupon period"):
        find_coupon_period(before_issue)
    with pytest.raises(ValueError, match="Settlement cannot be before issue date"):
        generate_cashflows(before_issue)


def test_audit_long_first_and_long_final_stubs():
    # Long first stub: 2024-04-01 -> 2026-01-01 semiannual
    # Merges [2024-04-01, 2024-07-01] + [2024-07-01, 2025-01-01] into 275-day stub
    long_first = _make_bond(
        issue_date=date(2024, 4, 1),
        maturity_date=date(2026, 1, 1),
        settlement_date=date(2024, 10, 1),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        stub_convention=StubConvention.LONG_FIRST,
    )
    sched_first = generate_schedule(long_first)
    assert [(p.accrual_start, p.accrual_end, p.is_stub) for p in sched_first] == [
        (date(2024, 4, 1), date(2025, 1, 1), True),
        (date(2025, 1, 1), date(2025, 7, 1), False),
        (date(2025, 7, 1), date(2026, 1, 1), False),
    ]
    cfs_first = generate_cashflows(long_first)
    assert len(cfs_first) == 3
    assert cfs_first[0].interest_amount == (
        Decimal("10000") * Decimal("0.08") * (Decimal("275") / Decimal("365"))
    )
    assert cfs_first[1].interest_amount == (
        Decimal("10000") * Decimal("0.08") * (Decimal("181") / Decimal("365"))
    )
    assert cfs_first[2].interest_amount == (
        Decimal("10000") * Decimal("0.08") * (Decimal("184") / Decimal("365"))
    )
    assert [cf.principal_amount for cf in cfs_first] == [
        Decimal("0"),
        Decimal("0"),
        Decimal("10000"),
    ]
    # Accrued + remaining inside long first stub equals full stub coupon
    accrued_first = calculate_accrued_interest(long_first)
    assert accrued_first == Decimal("10000") * Decimal("0.08") * (Decimal("183") / Decimal("365"))
    remaining_first = Decimal("10000") * Decimal("0.08") * (Decimal("92") / Decimal("365"))
    assert abs((accrued_first + remaining_first) - cfs_first[0].interest_amount) < Decimal("1e-12")

    # Long final stub: 2024-01-01 -> 2025-10-01 semiannual
    # Merges [2025-01-01, 2025-07-01] + [2025-07-01, 2025-10-01] into 273-day stub
    long_final = _make_bond(
        issue_date=date(2024, 1, 1),
        maturity_date=date(2025, 10, 1),
        settlement_date=date(2025, 7, 1),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        stub_convention=StubConvention.LONG_FINAL,
    )
    sched_final = generate_schedule(long_final)
    assert [(p.accrual_start, p.accrual_end, p.is_stub) for p in sched_final] == [
        (date(2024, 1, 1), date(2024, 7, 1), False),
        (date(2024, 7, 1), date(2025, 1, 1), False),
        (date(2025, 1, 1), date(2025, 10, 1), True),
    ]
    cfs_final = generate_cashflows(long_final)
    assert len(cfs_final) == 1
    assert cfs_final[0].interest_amount == (
        Decimal("10000") * Decimal("0.08") * (Decimal("273") / Decimal("365"))
    )
    assert cfs_final[0].principal_amount == Decimal("10000")
    # 2025-07-01 is NOT a coupon date in LONG_FINAL; bond has accrued 181 days from 2025-01-01
    assert find_coupon_period(long_final) == (date(2025, 1, 1), date(2025, 10, 1))
    assert calculate_accrued_interest(long_final) == (
        Decimal("10000") * Decimal("0.08") * (Decimal("181") / Decimal("365"))
    )


def test_audit_eom_across_feb_leap_and_non_leap_forward_and_backward():
    # Jan 31 across Feb in leap year (2024-02-29) and non-leap year (2025-02-28)
    leap_backward = _make_bond(
        issue_date=date(2024, 1, 31),
        maturity_date=date(2024, 5, 31),
        settlement_date=date(2024, 1, 31),
        coupon_frequency=CouponFrequency.MONTHLY,
        end_of_month=True,
    )
    assert generate_coupon_dates(leap_backward) == [
        date(2024, 2, 29),
        date(2024, 3, 31),
        date(2024, 4, 30),
        date(2024, 5, 31),
    ]

    # Forward schedule (SHORT_FINAL) over consecutive EOMs spanning leap and non-leap Feb
    multi_eom_forward = _make_bond(
        issue_date=date(2024, 1, 31),
        maturity_date=date(2025, 4, 15),
        settlement_date=date(2024, 1, 31),
        coupon_frequency=CouponFrequency.QUARTERLY,
        end_of_month=True,
        stub_convention=StubConvention.SHORT_FINAL,
    )
    assert generate_coupon_dates(multi_eom_forward) == [
        date(2024, 4, 30),
        date(2024, 7, 31),
        date(2024, 10, 31),
        date(2025, 1, 31),
        date(2025, 4, 15),
    ]

    # Non-leap Feb 28 anchor with EOM=True backward spanning 2024-02-29 and 2025-02-28
    non_leap_eom_backward = _make_bond(
        issue_date=date(2024, 1, 31),
        maturity_date=date(2025, 2, 28),
        settlement_date=date(2024, 1, 31),
        coupon_frequency=CouponFrequency.MONTHLY,
        end_of_month=True,
    )
    dates = generate_coupon_dates(non_leap_eom_backward)
    assert dates[0] == date(2024, 2, 29)
    assert dates[1] == date(2024, 3, 31)
    assert dates[-2] == date(2025, 1, 31)
    assert dates[-1] == date(2025, 2, 28)
    assert len(dates) == 13


def test_audit_modified_following_month_boundary_and_holidays():
    # 1. Weekend at month boundary (2024-08-31 Sat -> next business day 2024-09-02 in Sept -> rolls back to 2024-08-30)
    assert adjust_business_day(
        date(2024, 8, 31),
        BusinessDayConvention.MODIFIED_FOLLOWING,
    ) == date(2024, 8, 30)

    # 2. Holiday AFTER month boundary (2024-09-02 Mon is holiday, 2024-08-31 Sat still rolls back to 2024-08-30)
    cal_after = HolidayCalendar(holidays=frozenset({date(2024, 9, 2)}))
    assert adjust_business_day(
        date(2024, 8, 31),
        BusinessDayConvention.MODIFIED_FOLLOWING,
        cal_after,
    ) == date(2024, 8, 30)

    # 3. Holiday BEFORE / ON month boundary (2024-08-30 Fri is holiday + 2024-08-31 Sat weekend -> rolls back to Thu 2024-08-29)
    cal_before = HolidayCalendar(holidays=frozenset({date(2024, 8, 30)}))
    assert adjust_business_day(
        date(2024, 8, 31),
        BusinessDayConvention.MODIFIED_FOLLOWING,
        cal_before,
    ) == date(2024, 8, 29)

    # 4. Weekday holiday on last day of month (2024-07-31 Wed -> next biz day 2024-08-01 -> rolls back to 2024-07-30)
    cal_month_end = HolidayCalendar(holidays=frozenset({date(2024, 7, 31)}))
    assert adjust_business_day(
        date(2024, 7, 31),
        BusinessDayConvention.MODIFIED_FOLLOWING,
        cal_month_end,
    ) == date(2024, 7, 30)

    # 5. Mid-month weekend with Friday holiday before it (2024-06-01 Sat, 2024-05-31 Fri holiday -> stays in June at 2024-06-03 Mon)
    cal_mid = HolidayCalendar(holidays=frozenset({date(2024, 5, 31)}))
    assert adjust_business_day(
        date(2024, 6, 1),
        BusinessDayConvention.MODIFIED_FOLLOWING,
        cal_mid,
    ) == date(2024, 6, 3)


def test_rollback_settlement_preceding_validation():
    # Contractual coupon 2024-09-01 (Sun), holiday 2024-08-30 (Fri) -> payment 2024-08-29 (Thu)
    # Contractual maturity 2025-03-01 (Sat) -> payment 2025-02-28 (Fri)
    calendar = HolidayCalendar(name="ROLLBACK", holidays=frozenset({date(2024, 8, 30)}))
    base_params = dict(
        issue_date=date(2024, 3, 1),
        maturity_date=date(2025, 3, 1),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_365_FIXED,
        business_day_convention=BusinessDayConvention.PRECEDING,
        holiday_calendar=calendar,
    )

    # Before adjusted payment_date (2024-08-28 < 2024-08-29): valid, payment dates strictly future
    b_before = _make_bond(settlement_date=date(2024, 8, 28), **base_params)
    cfs = generate_cashflows(b_before)
    assert [cf.payment_date for cf in cfs] == [date(2024, 8, 29), date(2025, 2, 28)]
    assert all(cf.payment_date > b_before.settlement_date for cf in cfs)
    assert find_coupon_period(b_before) == (date(2024, 3, 1), date(2024, 9, 1))
    assert calculate_accrued_interest(b_before) > Decimal("0")
    assert price_bond(b_before, Decimal("0.10")) > Decimal("0")

    # On or between adjusted payment_date (2024-08-29) and accrual_end (2024-09-01): rejected consistently
    for rollback_date in (date(2024, 8, 29), date(2024, 8, 30), date(2024, 8, 31)):
        b_rollback = _make_bond(settlement_date=rollback_date, **base_params)
        with pytest.raises(ValueError, match="Unsupported settlement date"):
            generate_cashflows(b_rollback)
        with pytest.raises(ValueError, match="Unsupported settlement date"):
            find_coupon_period(b_rollback)
        with pytest.raises(ValueError, match="Unsupported settlement date"):
            calculate_accrued_interest(b_rollback)
        with pytest.raises(ValueError, match="Unsupported settlement date"):
            price_bond(b_rollback, Decimal("0.10"))

    # On contractual accrual_end (2024-09-01): first coupon excluded, period 2 begins
    b_on_accrual_end = _make_bond(settlement_date=date(2024, 9, 1), **base_params)
    cfs_after = generate_cashflows(b_on_accrual_end)
    assert [cf.payment_date for cf in cfs_after] == [date(2025, 2, 28)]
    assert find_coupon_period(b_on_accrual_end) == (date(2024, 9, 1), date(2025, 3, 1))
    assert calculate_accrued_interest(b_on_accrual_end) == Decimal("0")

    # Final period rollback before maturity (2025-02-28 <= settlement < 2025-03-01)
    for final_rollback in (date(2025, 2, 28),):
        b_final = _make_bond(settlement_date=final_rollback, **base_params)
        with pytest.raises(ValueError, match="Unsupported settlement date"):
            generate_cashflows(b_final)
        with pytest.raises(ValueError, match="Unsupported settlement date"):
            price_bond(b_final, Decimal("0.10"))


def test_rollback_settlement_modified_following_validation():
    # EOM schedule: accrual_end 2024-08-31 (Sat) -> payment 2024-08-30 (Fri) under MODIFIED_FOLLOWING
    base_params = dict(
        issue_date=date(2024, 2, 29),
        maturity_date=date(2025, 2, 28),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_365_FIXED,
        end_of_month=True,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
    )

    # Before adjusted payment_date (2024-08-29): valid
    b_before = _make_bond(settlement_date=date(2024, 8, 29), **base_params)
    cfs = generate_cashflows(b_before)
    assert [cf.payment_date for cf in cfs] == [date(2024, 8, 30), date(2025, 2, 28)]
    assert all(cf.payment_date > b_before.settlement_date for cf in cfs)
    assert find_coupon_period(b_before) == (date(2024, 2, 29), date(2024, 8, 31))
    assert price_bond(b_before, Decimal("0.10")) > Decimal("0")

    # On adjusted payment_date (2024-08-30) before accrual_end (2024-08-31): rejected consistently
    b_on_payment = _make_bond(settlement_date=date(2024, 8, 30), **base_params)
    with pytest.raises(ValueError, match="Unsupported settlement date"):
        generate_cashflows(b_on_payment)
    with pytest.raises(ValueError, match="Unsupported settlement date"):
        find_coupon_period(b_on_payment)
    with pytest.raises(ValueError, match="Unsupported settlement date"):
        calculate_accrued_interest(b_on_payment)
    with pytest.raises(ValueError, match="Unsupported settlement date"):
        price_bond(b_on_payment, Decimal("0.10"))

    # On contractual accrual_end (2024-08-31): already-paid 2024-08-30 coupon is NOT included
    b_on_accrual_end = _make_bond(settlement_date=date(2024, 8, 31), **base_params)
    cfs_after = generate_cashflows(b_on_accrual_end)
    assert [cf.payment_date for cf in cfs_after] == [date(2025, 2, 28)]
    assert all(cf.payment_date > b_on_accrual_end.settlement_date for cf in cfs_after)
    assert find_coupon_period(b_on_accrual_end) == (date(2024, 8, 31), date(2025, 2, 28))
    assert calculate_accrued_interest(b_on_accrual_end) == Decimal("0")
    assert price_bond(b_on_accrual_end, Decimal("0.10")) > Decimal("0")

    # Override holiday_calendar directly on generate_cashflows triggers same guard
    b_holiday_override = _make_bond(
        issue_date=date(2024, 1, 31),
        maturity_date=date(2025, 1, 31),
        settlement_date=date(2024, 7, 30),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        end_of_month=True,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
    )
    cal_july_31 = HolidayCalendar(holidays=frozenset({date(2024, 7, 31)}))
    with pytest.raises(ValueError, match="Unsupported settlement date"):
        generate_cashflows(b_holiday_override, holiday_calendar=cal_july_31)