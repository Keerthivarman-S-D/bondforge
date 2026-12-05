from decimal import Decimal

from pydantic import BaseModel

from bondforge.cashflows.generator import generate_cashflows
from bondforge.models.bond import Bond, CouponFrequency
from bondforge.pricing.accrued_interest import find_coupon_period
from bondforge.pricing.bond_pricer import FREQUENCY_MAP, price_bond


MIN_SEARCH_YIELD = Decimal("-0.999999")
MAX_SEARCH_YIELD = Decimal("100")

_NEGATIVE_PROBE_POINTS: tuple[Decimal, ...] = (
    Decimal("-0.1"),
    Decimal("-0.25"),
    Decimal("-0.5"),
    Decimal("-0.75"),
    Decimal("-0.9"),
    Decimal("-0.99"),
    Decimal("-0.999"),
    MIN_SEARCH_YIELD,
)


def _validate_positive_decimal(value: Decimal, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, Decimal):
        raise TypeError(f"{name} must be a Decimal")
    if not value.is_finite():
        raise ValueError(f"{name} must be a finite Decimal")
    if value <= Decimal("0"):
        raise ValueError(f"{name} must be greater than zero")
    return value


def calculate_ytm(
    bond: Bond,
    target_dirty_price: Decimal,
    tolerance: Decimal = Decimal("1e-8"),
    max_iterations: int = 200,
) -> Decimal:
    """Solve annual nominal yield to maturity (YTM) via Bisection.

    Solves ``price_bond(bond, annual_yield) - target_dirty_price = 0`` within
    the configured numerical search domain
    ``[MIN_SEARCH_YIELD, MAX_SEARCH_YIELD]`` (``[-0.999999, 100]``), consistent
    with the ``YieldQuote`` constraint (``annual_yield > -1``) and
    coupon-frequency periodic compounding in ``price_bond``.

    Note: Mathematically valid roots can exist outside
    ``[MIN_SEARCH_YIELD, MAX_SEARCH_YIELD]``; when a bracket cannot be found
    within those search limits, ``ValueError`` is raised explicitly.
    """
    if not isinstance(bond, Bond):
        raise TypeError("bond must be a Bond")

    _validate_positive_decimal(target_dirty_price, "target_dirty_price")
    _validate_positive_decimal(tolerance, "tolerance")

    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
        raise TypeError("max_iterations must be an integer")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")

    def objective(annual_yield: Decimal) -> Decimal:
        return price_bond(bond, annual_yield) - target_dirty_price

    f_zero = objective(Decimal("0"))
    if abs(f_zero) <= tolerance:
        return Decimal("0")

    if f_zero > Decimal("0"):
        low = Decimal("0")
        f_low = f_zero
        high: Decimal | None = None
        f_high = Decimal("0")

        candidate = (
            bond.coupon_rate if bond.coupon_rate > Decimal("0") else Decimal("0.10")
        )
        candidate = min(candidate, MAX_SEARCH_YIELD)

        while True:
            f_cand = objective(candidate)
            if abs(f_cand) <= tolerance:
                return candidate
            if f_cand < Decimal("0"):
                high = candidate
                f_high = f_cand
                break
            low = candidate
            f_low = f_cand
            if candidate == MAX_SEARCH_YIELD:
                break
            candidate = min(candidate * Decimal("2"), MAX_SEARCH_YIELD)

        if high is None:
            raise ValueError(
                "Unable to establish a bracket within the configured search limits "
                f"[{MIN_SEARCH_YIELD}, {MAX_SEARCH_YIELD}]: target_dirty_price "
                f"({target_dirty_price}) is below the price at MAX_SEARCH_YIELD "
                f"({MAX_SEARCH_YIELD})"
            )
    else:
        if bond.coupon_frequency != CouponFrequency.ANNUAL:
            max_domain_price = price_bond(bond, Decimal("-1"))
            if target_dirty_price >= max_domain_price:
                raise ValueError(
                    "No solution within the supported yield domain "
                    "(annual_yield > -1): target_dirty_price "
                    f"({target_dirty_price}) meets or exceeds the finite upper "
                    f"price limit ({max_domain_price}) as annual_yield approaches -1"
                )

        high = Decimal("0")
        f_high = f_zero
        low_bound: Decimal | None = None
        f_low = Decimal("0")

        for probe in _NEGATIVE_PROBE_POINTS:
            f_probe = objective(probe)
            if abs(f_probe) <= tolerance:
                return probe
            if f_probe > Decimal("0"):
                low_bound = probe
                f_low = f_probe
                break
            high = probe
            f_high = f_probe

        if low_bound is None:
            raise ValueError(
                "Unable to establish a bracket within the configured search limits "
                f"[{MIN_SEARCH_YIELD}, {MAX_SEARCH_YIELD}]: target_dirty_price "
                f"({target_dirty_price}) exceeds the price at MIN_SEARCH_YIELD "
                f"({MIN_SEARCH_YIELD})"
            )
        low = low_bound

    last_residual = min(abs(f_low), abs(f_high))
    for _ in range(max_iterations):
        mid = (low + high) / Decimal("2")
        if mid == low or mid == high:
            raise ValueError(
                "Numerical precision exhausted before achieving price tolerance: "
                f"bracket [{low}, {high}] cannot be bisected further "
                f"(last_residual={last_residual}, tolerance={tolerance})"
            )

        f_mid = objective(mid)
        last_residual = abs(f_mid)
        if last_residual <= tolerance:
            return mid

        if f_mid > Decimal("0"):
            low = mid
            f_low = f_mid
        else:
            high = mid
            f_high = f_mid

    raise ValueError(
        f"YTM solver failed to converge within {max_iterations} iterations "
        f"(last_residual={last_residual}, tolerance={tolerance})"
    )


class BondRiskMetrics(BaseModel):
    """Single-bond parallel yield-risk metrics computed on dirty price."""

    dirty_price: Decimal
    annual_yield: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal


def _compute_risk_metrics(bond: Bond, annual_yield: Decimal) -> BondRiskMetrics:
    """Compute dirty price, duration, convexity, and DV01 in one cash-flow pass.

    Assumptions and conventions:
    - Reuses ``FREQUENCY_MAP``, ``find_coupon_period``, and
      ``generate_cashflows`` identically to ``price_bond``.
    - Uses periodic compounding at ``bond.coupon_frequency``:
      ``discount_base = 1 + annual_yield / payments_per_year > 0``.
    - ``dv01`` is reported as a positive magnitude (currency-unit price decline
      for a +1 bp increase in annual yield: ``modified_duration * dirty_price * 0.0001``).
    - Measures sensitivity to parallel shifts in single-YTM yield assuming
      fixed cash-flow amounts (not key-rate duration or demand elasticity).
    """
    if not isinstance(bond, Bond):
        raise TypeError("bond must be a Bond")

    if bond.coupon_frequency not in FREQUENCY_MAP:
        raise ValueError(f"Unsupported coupon frequency: {bond.coupon_frequency}")

    if isinstance(annual_yield, bool) or not isinstance(annual_yield, Decimal):
        raise TypeError("annual_yield must be a Decimal")

    if not annual_yield.is_finite():
        raise ValueError("annual_yield must be a finite Decimal")

    payments_per_year = FREQUENCY_MAP[bond.coupon_frequency]
    payments_per_year_dec = Decimal(payments_per_year)
    periodic_yield = annual_yield / payments_per_year_dec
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

    dirty_price = Decimal("0")
    weighted_time_sum = Decimal("0")
    convexity_weighted_sum = Decimal("0")

    for period_offset, cashflow in enumerate(cashflows):
        alpha = remaining_fraction + Decimal(period_offset)
        discount_factor = discount_base ** alpha
        pv = cashflow.total_amount / discount_factor
        time_in_years = alpha / payments_per_year_dec

        dirty_price += pv
        weighted_time_sum += time_in_years * pv
        convexity_weighted_sum += alpha * (alpha + Decimal("1")) * pv

    if dirty_price <= Decimal("0"):
        raise ValueError("Dirty price must be positive to compute risk metrics")

    macaulay_duration = weighted_time_sum / dirty_price
    modified_duration = macaulay_duration / discount_base
    convexity = convexity_weighted_sum / (
        dirty_price * (payments_per_year_dec ** 2) * (discount_base ** 2)
    )
    dv01 = modified_duration * dirty_price * Decimal("0.0001")

    return BondRiskMetrics(
        dirty_price=dirty_price,
        annual_yield=annual_yield,
        macaulay_duration=macaulay_duration,
        modified_duration=modified_duration,
        convexity=convexity,
        dv01=dv01,
    )


def calculate_macaulay_duration(bond: Bond, annual_yield: Decimal) -> Decimal:
    """Calculate Macaulay duration in years consistent with ``price_bond``."""
    return _compute_risk_metrics(bond, annual_yield).macaulay_duration


def calculate_modified_duration(bond: Bond, annual_yield: Decimal) -> Decimal:
    """Calculate Modified duration (``macaulay_duration / (1 + periodic_yield)``)."""
    return _compute_risk_metrics(bond, annual_yield).modified_duration


def calculate_convexity(bond: Bond, annual_yield: Decimal) -> Decimal:
    """Calculate analytic bond convexity with respect to annual yield."""
    return _compute_risk_metrics(bond, annual_yield).convexity


def calculate_dv01(bond: Bond, annual_yield: Decimal) -> Decimal:
    """Calculate DV01 as positive currency-unit price sensitivity per +1 bp yield shift."""
    return _compute_risk_metrics(bond, annual_yield).dv01


def calculate_risk_metrics(bond: Bond, annual_yield: Decimal) -> BondRiskMetrics:
    """Calculate dirty price, duration, convexity, and DV01 in one cash-flow pass."""
    return _compute_risk_metrics(bond, annual_yield)
