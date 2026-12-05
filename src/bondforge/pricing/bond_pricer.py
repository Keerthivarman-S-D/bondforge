from decimal import Decimal

from bondforge.cashflows.generator import generate_cashflows
from bondforge.models.bond import Bond, CouponFrequency
from bondforge.pricing.accrued_interest import find_coupon_period


FREQUENCY_MAP: dict[CouponFrequency, int] = {
    CouponFrequency.ANNUAL: 1,
    CouponFrequency.SEMIANNUAL: 2,
    CouponFrequency.QUARTERLY: 4,
    CouponFrequency.MONTHLY: 12,
}


def price_bond(bond: Bond, annual_yield: Decimal) -> Decimal:
    """Calculate the dirty (full) present-value price of a bond as of settlement.

    Assumptions:
    - Periodic yield compounding at ``bond.coupon_frequency``:
      ``periodic_yield = annual_yield / payments_per_year``.
    - Regular coupon periods with fractional-period discounting for the first
      remaining cash flow:
      ``remaining_fraction = remaining_days / coupon_period_days``, where
      ``remaining_days = (next_coupon - settlement_date).days`` and
      ``coupon_period_days = (next_coupon - previous_coupon).days``.
    - Subsequent cash flows are discounted with exponents
      ``remaining_fraction + 1``, ``remaining_fraction + 2``, etc.
    - Finite ``annual_yield`` values satisfying ``1 + periodic_yield > 0`` are
      supported.
    """
    if not isinstance(bond, Bond):
        raise TypeError("bond must be a Bond")

    if bond.coupon_frequency not in FREQUENCY_MAP:
        raise ValueError(f"Unsupported coupon frequency: {bond.coupon_frequency}")

    if not isinstance(annual_yield, Decimal):
        raise TypeError("annual_yield must be a Decimal")

    if not annual_yield.is_finite():
        raise ValueError("annual_yield must be a finite Decimal")

    payments_per_year = FREQUENCY_MAP[bond.coupon_frequency]
    periodic_yield = annual_yield / Decimal(payments_per_year)
    discount_base = Decimal("1") + periodic_yield

    if discount_base <= Decimal("0"):
        raise ValueError(
            "Unsupported annual_yield: 1 + periodic_yield must be greater than zero"
        )

    previous_coupon, next_coupon = find_coupon_period(bond)
    coupon_period_days = (next_coupon - previous_coupon).days
    remaining_days = (next_coupon - bond.settlement_date).days

    if coupon_period_days <= 0 or remaining_days <= 0:
        raise ValueError("Invalid coupon period boundaries for settlement date")

    remaining_fraction = Decimal(remaining_days) / Decimal(coupon_period_days)

    cashflows = generate_cashflows(bond)
    if not cashflows:
        raise ValueError("No remaining cash flows after settlement date")

    present_value = Decimal("0")
    for period_offset, cashflow in enumerate(cashflows):
        exponent = remaining_fraction + Decimal(period_offset)
        discount_factor = discount_base ** exponent
        present_value += cashflow.total_amount / discount_factor

    return present_value