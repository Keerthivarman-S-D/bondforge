from datetime import date
from decimal import Decimal

from bondforge.cashflows.models import CashFlow
from bondforge.conventions.calendars import HolidayCalendar
from bondforge.conventions.day_count import year_fraction
from bondforge.models.bond import Bond, CouponFrequency, DayCountConvention
from bondforge.schedule.generator import (
    generate_schedule,
    validate_settlement_against_period,
)


FREQUENCY_MAP = {
    CouponFrequency.ANNUAL: 1,
    CouponFrequency.SEMIANNUAL: 2,
    CouponFrequency.QUARTERLY: 4,
    CouponFrequency.MONTHLY: 12,
}


def _validate_coupon_inputs(face_value: Decimal, coupon_rate: Decimal) -> None:
    if (
        isinstance(face_value, bool)
        or not isinstance(face_value, Decimal)
        or not face_value.is_finite()
        or face_value <= Decimal("0")
    ):
        raise ValueError("face_value must be a positive finite Decimal")

    if (
        isinstance(coupon_rate, bool)
        or not isinstance(coupon_rate, Decimal)
        or not coupon_rate.is_finite()
        or coupon_rate < Decimal("0")
    ):
        raise ValueError("coupon_rate must be a non-negative finite Decimal")


def calculate_coupon(
    face_value: Decimal,
    coupon_rate: Decimal,
    frequency: CouponFrequency,
) -> Decimal:
    """Calculate nominal equal-period coupon amount from payment frequency."""
    _validate_coupon_inputs(face_value, coupon_rate)

    if frequency not in FREQUENCY_MAP:
        raise ValueError(f"Unsupported coupon frequency: {frequency}")

    payments_per_year = FREQUENCY_MAP[frequency]

    return face_value * coupon_rate / Decimal(payments_per_year)


def calculate_interest(
    face_value: Decimal,
    coupon_rate: Decimal,
    start_date: date,
    end_date: date,
    day_count: DayCountConvention,
) -> Decimal:
    """Calculate interest over [start_date, end_date] using ``day_count``."""
    _validate_coupon_inputs(face_value, coupon_rate)

    accrual_fraction = year_fraction(start_date, end_date, day_count)
    return face_value * coupon_rate * accrual_fraction


def generate_cashflows(
    bond: Bond,
    holiday_calendar: HolidayCalendar | None = None,
) -> list[CashFlow]:
    """Generate remaining coupon and principal cash flows after settlement.

    Assumptions:
    - Interest is accrued over contractual ``[accrual_start, accrual_end]``
      dates using ``bond.day_count``, while ``CashFlow.payment_date`` reflects
      the business-day-adjusted payment date.
    - Simplified coupon-entitlement rule: a period is included iff
      ``period.accrual_end > bond.settlement_date`` (and ``payment_date >
      bond.settlement_date``). If a backward-adjusted ``payment_date`` causes
      ``payment_date <= bond.settlement_date < accrual_end``, ``ValueError`` is
      raised rather than emitting an already-paid cash flow or silently
      shifting accrual boundaries. No market-specific ex-dividend or
      record-date offset is assumed.
    """
    if bond.settlement_date < bond.issue_date:
        raise ValueError("Settlement cannot be before issue date")

    schedule = generate_schedule(bond, holiday_calendar=holiday_calendar)

    cashflows: list[CashFlow] = []

    for period in schedule:
        validate_settlement_against_period(period, bond.settlement_date)

        # Ignore periods whose contractual accrual end is on or before settlement.
        if period.accrual_end <= bond.settlement_date:
            continue

        interest = calculate_interest(
            face_value=bond.face_value,
            coupon_rate=bond.coupon_rate,
            start_date=period.accrual_start,
            end_date=period.accrual_end,
            day_count=bond.day_count,
        )

        is_maturity = period.accrual_end == bond.maturity_date
        principal = bond.face_value if is_maturity else Decimal("0")
        total = interest + principal

        cashflows.append(
            CashFlow(
                payment_date=period.payment_date,
                interest_amount=interest,
                principal_amount=principal,
                total_amount=total,
            )
        )

    return cashflows