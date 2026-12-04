from calendar import monthrange
from datetime import date

from pydantic import BaseModel, model_validator

from bondforge.conventions.calendars import (
    BusinessDayConvention,
    HolidayCalendar,
    adjust_business_day,
)
from bondforge.models.bond import Bond, CouponFrequency, StubConvention


FREQUENCY_MONTHS = {
    CouponFrequency.ANNUAL: 12,
    CouponFrequency.SEMIANNUAL: 6,
    CouponFrequency.QUARTERLY: 3,
    CouponFrequency.MONTHLY: 1,
}


class SchedulePeriod(BaseModel):
    """Single coupon accrual and payment period.

    ``accrual_start`` and ``accrual_end`` are contractual unadjusted dates used
    for day-count interest calculations; ``payment_date`` is adjusted according
    to the bond's business-day convention and holiday calendar.
    """

    accrual_start: date
    accrual_end: date
    payment_date: date
    is_stub: bool = False

    @model_validator(mode="after")
    def validate_period(self) -> "SchedulePeriod":
        if self.accrual_end <= self.accrual_start:
            raise ValueError("accrual_end must be after accrual_start")
        return self


def _is_month_end(target_date: date) -> bool:
    return target_date.day == monthrange(target_date.year, target_date.month)[1]


def shift_months(
    original_date: date,
    months: int,
    *,
    end_of_month: bool = False,
) -> date:
    """Shift ``original_date`` by ``months`` (positive or negative).

    If ``end_of_month`` is True and ``original_date`` is the last calendar day
    of its month, the shifted date is placed on the last day of the target
    month; otherwise the day is clamped to the target month's length.
    """
    month_index = original_date.year * 12 + (original_date.month - 1) + months
    year = month_index // 12
    month = month_index % 12 + 1
    last_day = monthrange(year, month)[1]

    if end_of_month and _is_month_end(original_date):
        day = last_day
    else:
        day = min(original_date.day, last_day)

    return date(year, month, day)


def subtract_months(
    original_date: date,
    months: int,
    *,
    end_of_month: bool = False,
) -> date:
    """Move backward from ``original_date``, with optional EOM alignment."""
    return shift_months(original_date, -months, end_of_month=end_of_month)


def _build_backward_boundaries(
    issue_date: date,
    maturity_date: date,
    interval: int,
    end_of_month: bool,
    stub_convention: StubConvention,
) -> tuple[list[date], bool, bool]:
    """Build unadjusted accrual boundaries anchored at ``maturity_date``."""
    boundaries = [maturity_date]
    step = 1
    aligned = False

    while True:
        candidate = shift_months(
            maturity_date,
            -step * interval,
            end_of_month=end_of_month,
        )
        if candidate <= issue_date:
            aligned = candidate == issue_date
            break
        boundaries.append(candidate)
        step += 1

    boundaries.reverse()

    if aligned:
        return [issue_date] + boundaries, False, False

    if stub_convention == StubConvention.NONE:
        raise ValueError(
            "Issue date and maturity date do not align with regular coupon "
            "periods; specify an explicit stub_convention"
        )

    if stub_convention == StubConvention.SHORT_FIRST:
        return [issue_date] + boundaries, True, False

    if stub_convention == StubConvention.LONG_FIRST:
        if len(boundaries) < 2:
            raise ValueError(
                "Cannot form a long first stub when tenor is shorter than one "
                "regular coupon period"
            )
        return [issue_date] + boundaries[1:], True, False

    raise ValueError(f"Unsupported backward stub convention: {stub_convention!r}")


def _build_forward_boundaries(
    issue_date: date,
    maturity_date: date,
    interval: int,
    end_of_month: bool,
    stub_convention: StubConvention,
) -> tuple[list[date], bool, bool]:
    """Build unadjusted accrual boundaries anchored at ``issue_date``."""
    boundaries = [issue_date]
    step = 1
    aligned = False

    while True:
        candidate = shift_months(
            issue_date,
            step * interval,
            end_of_month=end_of_month,
        )
        if candidate >= maturity_date:
            aligned = candidate == maturity_date
            break
        boundaries.append(candidate)
        step += 1

    if aligned:
        return boundaries + [maturity_date], False, False

    if stub_convention == StubConvention.SHORT_FINAL:
        return boundaries + [maturity_date], False, True

    if stub_convention == StubConvention.LONG_FINAL:
        if len(boundaries) < 2:
            raise ValueError(
                "Cannot form a long final stub when tenor is shorter than one "
                "regular coupon period"
            )
        return boundaries[:-1] + [maturity_date], False, True

    raise ValueError(f"Unsupported forward stub convention: {stub_convention!r}")


def generate_schedule(
    bond: Bond,
    holiday_calendar: HolidayCalendar | None = None,
) -> list[SchedulePeriod]:
    """Generate contractual accrual periods and adjusted payment dates."""
    if bond.coupon_frequency not in FREQUENCY_MONTHS:
        raise ValueError(f"Unsupported coupon frequency: {bond.coupon_frequency!r}")

    if not isinstance(bond.stub_convention, StubConvention):
        raise ValueError(f"Unsupported stub convention: {bond.stub_convention!r}")

    if not isinstance(bond.business_day_convention, BusinessDayConvention):
        raise ValueError(
            f"Unsupported business-day convention: {bond.business_day_convention!r}"
        )

    if bond.issue_date >= bond.maturity_date:
        raise ValueError("Issue date must be before maturity date")

    interval = FREQUENCY_MONTHS[bond.coupon_frequency]
    effective_calendar = holiday_calendar or bond.holiday_calendar

    if bond.stub_convention in (
        StubConvention.SHORT_FINAL,
        StubConvention.LONG_FINAL,
    ):
        boundaries, has_first_stub, has_final_stub = _build_forward_boundaries(
            bond.issue_date,
            bond.maturity_date,
            interval,
            bond.end_of_month,
            bond.stub_convention,
        )
    else:
        boundaries, has_first_stub, has_final_stub = _build_backward_boundaries(
            bond.issue_date,
            bond.maturity_date,
            interval,
            bond.end_of_month,
            bond.stub_convention,
        )

    period_count = len(boundaries) - 1
    periods: list[SchedulePeriod] = []

    for index in range(period_count):
        accrual_start = boundaries[index]
        accrual_end = boundaries[index + 1]
        payment_date = adjust_business_day(
            accrual_end,
            bond.business_day_convention,
            effective_calendar,
        )
        is_stub = (index == 0 and has_first_stub) or (
            index == period_count - 1 and has_final_stub
        )
        periods.append(
            SchedulePeriod(
                accrual_start=accrual_start,
                accrual_end=accrual_end,
                payment_date=payment_date,
                is_stub=is_stub,
            )
        )

    return periods


def generate_coupon_dates(
    bond: Bond,
    holiday_calendar: HolidayCalendar | None = None,
) -> list[date]:
    """Generate coupon payment dates (adjusted per business-day convention)."""
    return [
        period.payment_date
        for period in generate_schedule(bond, holiday_calendar=holiday_calendar)
    ]


def validate_settlement_against_period(
    period: SchedulePeriod,
    settlement_date: date,
) -> None:
    """Reject settlement in ``[payment_date, accrual_end)`` on rollback periods.

    When a business-day convention (such as ``PRECEDING`` or backward-rolling
    ``MODIFIED_FOLLOWING``) adjusts ``payment_date`` earlier than
    ``accrual_end``, settling on or after ``payment_date`` and before
    ``accrual_end`` creates an ambiguous coupon-entitlement state without
    record-date or ex-dividend support. Raise ``ValueError`` explicitly rather
    than returning potentially incorrect cash flows, accrued interest, or
    prices.
    """
    if period.payment_date <= settlement_date < period.accrual_end:
        raise ValueError(
            "Unsupported settlement date: settlement falls on or after adjusted "
            f"payment_date ({period.payment_date}) and before contractual "
            f"accrual_end ({period.accrual_end})"
        )