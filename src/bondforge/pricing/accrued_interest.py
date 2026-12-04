
from datetime import date
from decimal import Decimal

from bondforge.cashflows.generator import calculate_interest
from bondforge.models.bond import Bond
from bondforge.schedule.generator import (
    generate_schedule,
    validate_settlement_against_period,
)


def find_coupon_period(bond: Bond) -> tuple[date, date]:
    """Return contractual ``(accrual_start, accrual_end)`` containing settlement."""
    for period in generate_schedule(bond):
        if period.accrual_start <= bond.settlement_date < period.accrual_end:
            validate_settlement_against_period(period, bond.settlement_date)
            return period.accrual_start, period.accrual_end

    raise ValueError("Unable to find coupon period")


def calculate_accrued_interest(bond: Bond) -> Decimal:
    """Calculate accrued interest from the previous coupon date to settlement.

    Uses ``bond.day_count`` via the shared ``calculate_interest`` helper.
    """
    previous_coupon, _ = find_coupon_period(bond)

    return calculate_interest(
        face_value=bond.face_value,
        coupon_rate=bond.coupon_rate,
        start_date=previous_coupon,
        end_date=bond.settlement_date,
        day_count=bond.day_count,
    )
