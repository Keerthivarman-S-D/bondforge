from bisect import bisect_left
from decimal import Decimal

from pydantic import ValidationError

from bondforge.cashflows.generator import generate_cashflows
from bondforge.conventions.day_count import year_fraction
from bondforge.models.bond import Bond
from bondforge.models.yield_curve import (
    CompoundingConvention,
    CurveDV01Result,
    CurvePricingResult,
    DiscountFactor,
    DiscountedCashFlow,
    ExtrapolationPolicy,
    ForwardRate,
    InterpolationMethod,
    KeyRateDurationNode,
    KeyRateDurationResult,
    YieldCurve,
    YieldCurvePoint,
)
from bondforge.pricing.accrued_interest import calculate_accrued_interest
from bondforge.pricing.price_conventions import calculate_clean_price


MIN_BUMP_SIZE = Decimal("1e-8")


def _validate_finite_decimal(value: Decimal, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, Decimal):
        raise TypeError(f"{name} must be a Decimal")
    if not value.is_finite():
        raise ValueError(f"{name} must be a finite Decimal")
    return value


def _validate_non_negative_tenor(tenor_years: Decimal) -> Decimal:
    _validate_finite_decimal(tenor_years, "tenor_years")
    if tenor_years < Decimal("0"):
        raise ValueError("tenor_years cannot be negative")
    return tenor_years


def interpolate_zero_rate(
    curve: YieldCurve,
    tenor_years: Decimal,
) -> Decimal:
    """Interpolate a zero-coupon rate from ``curve`` at ``tenor_years``.

    Assumptions:
    - Uses piecewise linear interpolation on zero rates between adjacent curve
      tenors when ``curve.interpolation == InterpolationMethod.LINEAR``.
    - Returns the exact stored zero rate when ``tenor_years`` matches a curve
      point.
    - Outside ``[t_min, t_max]``, ``ExtrapolationPolicy.REJECT`` raises
      ``ValueError`` and ``ExtrapolationPolicy.FLAT`` returns the nearest
      endpoint rate. For a single-point curve, ``REJECT`` permits only the exact
      knot tenor, whereas ``FLAT`` returns that rate for all non-negative tenors.
    """
    if not isinstance(curve, YieldCurve):
        raise TypeError("curve must be a YieldCurve")

    _validate_non_negative_tenor(tenor_years)

    if curve.interpolation != InterpolationMethod.LINEAR:
        raise ValueError(f"Unsupported interpolation method: {curve.interpolation!r}")

    if curve.extrapolation not in (
        ExtrapolationPolicy.REJECT,
        ExtrapolationPolicy.FLAT,
    ):
        raise ValueError(f"Unsupported extrapolation policy: {curve.extrapolation!r}")

    points = curve.points
    tenors = [p.tenor_years for p in points]

    if tenor_years < tenors[0]:
        if curve.extrapolation == ExtrapolationPolicy.REJECT:
            raise ValueError(
                f"Tenor {tenor_years} is below minimum curve tenor {tenors[0]} "
                "with extrapolation policy REJECT"
            )
        return points[0].zero_rate

    if tenor_years > tenors[-1]:
        if curve.extrapolation == ExtrapolationPolicy.REJECT:
            raise ValueError(
                f"Tenor {tenor_years} exceeds maximum curve tenor {tenors[-1]} "
                "with extrapolation policy REJECT"
            )
        return points[-1].zero_rate

    idx = bisect_left(tenors, tenor_years)
    if tenors[idx] == tenor_years:
        return points[idx].zero_rate

    left = points[idx - 1]
    right = points[idx]
    weight = (tenor_years - left.tenor_years) / (right.tenor_years - left.tenor_years)
    return left.zero_rate + (right.zero_rate - left.zero_rate) * weight


def calculate_discount_factor(
    zero_rate: Decimal,
    tenor_years: Decimal,
    compounding: CompoundingConvention,
) -> Decimal:
    """Calculate the discount factor ``DF(t)`` for ``zero_rate`` at ``tenor_years``.

    Formulas (all computed in ``Decimal`` without intermediate rounding):
    - ``CONTINUOUS``: ``exp(-zero_rate * tenor_years)``
    - ``ANNUAL``: ``(1 + zero_rate) ** (-tenor_years)``
    - ``SEMIANNUAL``: ``(1 + zero_rate / 2) ** (-2 * tenor_years)``
    - ``tenor_years == 0``: returns ``Decimal("1")`` directly.
    """
    _validate_finite_decimal(zero_rate, "zero_rate")
    _validate_non_negative_tenor(tenor_years)

    if not isinstance(compounding, CompoundingConvention):
        raise ValueError(f"Unsupported compounding convention: {compounding!r}")

    if compounding == CompoundingConvention.ANNUAL:
        base = Decimal("1") + zero_rate
        if base <= Decimal("0"):
            raise ValueError(
                f"Invalid zero_rate for ANNUAL compounding: 1 + zero_rate must be > 0 (got {base})"
            )
        if tenor_years == Decimal("0"):
            return Decimal("1")
        return base ** (-tenor_years)

    if compounding == CompoundingConvention.SEMIANNUAL:
        base = Decimal("1") + zero_rate / Decimal("2")
        if base <= Decimal("0"):
            raise ValueError(
                "Invalid zero_rate for SEMIANNUAL compounding: "
                f"1 + zero_rate / 2 must be > 0 (got {base})"
            )
        if tenor_years == Decimal("0"):
            return Decimal("1")
        return base ** (-(Decimal("2") * tenor_years))

    if compounding == CompoundingConvention.CONTINUOUS:
        if tenor_years == Decimal("0"):
            return Decimal("1")
        return (-zero_rate * tenor_years).exp()

    raise ValueError(f"Unsupported compounding convention: {compounding!r}")


def discount_factor_for_tenor(
    curve: YieldCurve,
    tenor_years: Decimal,
) -> DiscountFactor:
    """Look up interpolated zero rate and compute discount factor on ``curve``."""
    if not isinstance(curve, YieldCurve):
        raise TypeError("curve must be a YieldCurve")

    _validate_non_negative_tenor(tenor_years)

    if tenor_years == Decimal("0"):
        return DiscountFactor(
            tenor_years=Decimal("0"),
            zero_rate=Decimal("0"),
            discount_factor=Decimal("1"),
        )

    zero_rate = interpolate_zero_rate(curve, tenor_years)
    discount_factor = calculate_discount_factor(
        zero_rate,
        tenor_years,
        curve.compounding,
    )
    return DiscountFactor(
        tenor_years=tenor_years,
        zero_rate=zero_rate,
        discount_factor=discount_factor,
    )


def _discount_bond_cashflows(
    bond: Bond,
    curve: YieldCurve,
) -> tuple[Decimal, list[DiscountedCashFlow]]:
    if not isinstance(bond, Bond):
        raise TypeError("bond must be a Bond")
    if not isinstance(curve, YieldCurve):
        raise TypeError("curve must be a YieldCurve")

    bond_currency = bond.currency.strip().upper()
    if bond_currency != curve.currency:
        raise ValueError(
            f"Currency mismatch: bond currency '{bond_currency}' does not match "
            f"curve currency '{curve.currency}'"
        )

    if curve.as_of_date != bond.settlement_date:
        raise ValueError(
            f"Valuation date mismatch: curve as_of_date ({curve.as_of_date}) "
            f"must equal bond settlement_date ({bond.settlement_date})"
        )

    cashflows = generate_cashflows(bond)
    if not cashflows:
        raise ValueError("No remaining cash flows after settlement date")

    dirty_price = Decimal("0")
    discounted_items: list[DiscountedCashFlow] = []

    for cashflow in cashflows:
        tenor_years = year_fraction(
            curve.as_of_date,
            cashflow.payment_date,
            curve.day_count,
        )
        df_entry = discount_factor_for_tenor(curve, tenor_years)
        pv = cashflow.total_amount * df_entry.discount_factor
        dirty_price += pv
        discounted_items.append(
            DiscountedCashFlow(
                payment_date=cashflow.payment_date,
                tenor_years=tenor_years,
                zero_rate=df_entry.zero_rate,
                discount_factor=df_entry.discount_factor,
                cashflow_amount=cashflow.total_amount,
                present_value=pv,
            )
        )

    return dirty_price, discounted_items


def price_bond_from_curve(bond: Bond, curve: YieldCurve) -> Decimal:
    """Calculate dirty present-value price of ``bond`` by discounting on ``curve``.

    Uses ``bond.day_count`` (via ``generate_cashflows``) for coupon accrual
    amounts and ``curve.day_count`` for mapping each cash flow's actual
    ``payment_date`` to curve maturity ``t`` from ``curve.as_of_date``.
    """
    dirty_price, _ = _discount_bond_cashflows(bond, curve)
    return dirty_price


def price_bond_from_curve_detailed(
    bond: Bond,
    curve: YieldCurve,
) -> CurvePricingResult:
    """Price ``bond`` from ``curve`` and return dirty, clean, accrued, and cash-flow details."""
    dirty_price, discounted_items = _discount_bond_cashflows(bond, curve)
    accrued_interest = calculate_accrued_interest(bond)
    clean_price = calculate_clean_price(dirty_price, accrued_interest)

    return CurvePricingResult(
        curve_id=curve.curve_id,
        as_of_date=curve.as_of_date,
        dirty_price=dirty_price,
        clean_price=clean_price,
        accrued_interest=accrued_interest,
        cashflows=discounted_items,
    )


def calculate_forward_rate(
    curve: YieldCurve,
    start_tenor: Decimal,
    end_tenor: Decimal,
) -> ForwardRate:
    """Calculate the implied forward rate on ``curve`` over ``[start_tenor, end_tenor]``.

    Uses discount factors from ``discount_factor_for_tenor()`` and the curve's
    compounding convention without intermediate rounding:
    - ``CONTINUOUS``: ``ln(DF1 / DF2) / delta``
    - ``ANNUAL``: ``(DF1 / DF2) ** (1 / delta) - 1``
    - ``SEMIANNUAL``: ``2 * ((DF1 / DF2) ** (1 / (2 * delta)) - 1)``
    """
    if not isinstance(curve, YieldCurve):
        raise TypeError("curve must be a YieldCurve")

    _validate_finite_decimal(start_tenor, "start_tenor")
    if start_tenor < Decimal("0"):
        raise ValueError("start_tenor cannot be negative")

    _validate_finite_decimal(end_tenor, "end_tenor")
    if end_tenor <= start_tenor:
        raise ValueError(
            "end_tenor must be strictly greater than start_tenor "
            f"(got start_tenor={start_tenor}, end_tenor={end_tenor})"
        )

    df1 = discount_factor_for_tenor(curve, start_tenor).discount_factor
    df2 = discount_factor_for_tenor(curve, end_tenor).discount_factor
    delta = end_tenor - start_tenor

    if not df1.is_finite() or df1 <= Decimal("0"):
        raise ValueError(
            f"Invalid discount factor at start_tenor={start_tenor}: {df1}"
        )
    if not df2.is_finite() or df2 <= Decimal("0"):
        raise ValueError(
            f"Invalid discount factor at end_tenor={end_tenor}: {df2}"
        )

    try:
        ratio = df1 / df2
    except ArithmeticError as exc:
        raise ValueError(
            f"Failed to compute discount factor ratio for [{start_tenor}, {end_tenor}]: {exc}"
        ) from exc

    if not ratio.is_finite() or ratio <= Decimal("0"):
        raise ValueError(
            f"Discount factor ratio DF({start_tenor}) / DF({end_tenor}) must be "
            f"finite and positive (got {ratio})"
        )

    try:
        if curve.compounding == CompoundingConvention.CONTINUOUS:
            forward = ratio.ln() / delta
        elif curve.compounding == CompoundingConvention.ANNUAL:
            forward = ratio ** (Decimal("1") / delta) - Decimal("1")
        elif curve.compounding == CompoundingConvention.SEMIANNUAL:
            forward = Decimal("2") * (
                ratio ** (Decimal("1") / (Decimal("2") * delta)) - Decimal("1")
            )
        else:
            raise ValueError(
                f"Unsupported compounding convention: {curve.compounding!r}"
            )
    except ArithmeticError as exc:
        raise ValueError(
            f"Decimal arithmetic failure calculating forward rate over "
            f"[{start_tenor}, {end_tenor}]: {exc}"
        ) from exc

    if not forward.is_finite():
        raise ValueError(
            f"Calculated forward rate is non-finite ({forward}) for "
            f"[{start_tenor}, {end_tenor}]"
        )

    return ForwardRate(
        curve_id=curve.curve_id,
        start_tenor=start_tenor,
        end_tenor=end_tenor,
        forward_rate=forward,
        compounding=curve.compounding,
    )


def _validate_bump_size(bump_size: Decimal) -> Decimal:
    _validate_finite_decimal(bump_size, "bump_size")
    if bump_size <= Decimal("0"):
        raise ValueError("bump_size must be greater than zero")
    if bump_size < MIN_BUMP_SIZE:
        raise ValueError(
            f"bump_size ({bump_size}) must be at least MIN_BUMP_SIZE ({MIN_BUMP_SIZE})"
        )
    return bump_size


def _build_bumped_curve(
    curve: YieldCurve,
    *,
    shift: Decimal,
    node_index: int | None = None,
) -> YieldCurve:
    """Return a new ``YieldCurve`` with one node or all nodes shifted by ``shift``."""
    direction = "upward" if shift >= Decimal("0") else "downward"
    if node_index is None:
        context_label = f"parallel {direction} shift ({shift})"
        bumped_points = [
            YieldCurvePoint(
                tenor_years=point.tenor_years,
                zero_rate=point.zero_rate + shift,
            )
            for point in curve.points
        ]
    else:
        target_tenor = curve.points[node_index].tenor_years
        context_label = f"node tenor={target_tenor} {direction} bump ({shift})"
        bumped_points = [
            YieldCurvePoint(
                tenor_years=point.tenor_years,
                zero_rate=point.zero_rate + shift if idx == node_index else point.zero_rate,
            )
            for idx, point in enumerate(curve.points)
        ]

    try:
        return YieldCurve(
            curve_id=curve.curve_id,
            currency=curve.currency,
            as_of_date=curve.as_of_date,
            day_count=curve.day_count,
            compounding=curve.compounding,
            interpolation=curve.interpolation,
            extrapolation=curve.extrapolation,
            points=bumped_points,
            source=curve.source,
            timestamp=curve.timestamp,
        )
    except (ValidationError, ValueError) as exc:
        raise ValueError(
            f"Invalid bumped yield curve for {context_label}: {exc}"
        ) from exc


def _price_bumped_curve(
    bond: Bond,
    bumped_curve: YieldCurve,
    *,
    context_label: str,
) -> Decimal:
    try:
        return price_bond_from_curve(bond, bumped_curve)
    except (ValidationError, ValueError, ArithmeticError) as exc:
        raise ValueError(
            f"Unable to price bumped yield curve ({context_label}): {exc}"
        ) from exc


def _compute_central_sensitivities(
    base_price: Decimal,
    up_price: Decimal,
    down_price: Decimal,
    bump_size: Decimal,
) -> tuple[Decimal, Decimal]:
    price_diff = up_price - down_price
    duration = -price_diff / (Decimal("2") * base_price * bump_size)
    dv01 = -price_diff / (Decimal("2") * bump_size) * Decimal("0.0001")
    return duration, dv01


def calculate_key_rate_durations(
    bond: Bond,
    curve: YieldCurve,
    bump_size: Decimal = Decimal("0.0001"),
) -> KeyRateDurationResult:
    """Calculate independent node-level key-rate durations and DV01s.

    Methodology & interpretation:
    - Uses central finite differences via bump-and-revalue: each curve node is
      bumped independently by ``+bump_size`` and ``-bump_size`` while holding
      all other nodes fixed and preserving all curve conventions.
    - Under linear zero-rate interpolation, bumping a single interior node
      creates a triangular (tent-shaped) perturbation across adjacent tenors
      ``[t_{i-1}, t_i, t_{i+1}]`` (and flat outside endpoints under
      ``ExtrapolationPolicy.FLAT``).
    - ``key_rate_duration = -(P_up - P_down) / (2 * P_base * bump_size)``.
    - ``key_rate_dv01 = -(P_up - P_down) / (2 * bump_size) * Decimal("0.0001")``
      represents the approximate dirty-price decline for a +1 bp upward shift at
      that node (normalized to 1 bp regardless of ``bump_size``).
    - Totals (``total_key_rate_duration``, ``total_node_dv01``) sum the
      independent node metrics directly without forcing exact reconciliation
      with ``calculate_curve_dv01()``.
    """
    if not isinstance(bond, Bond):
        raise TypeError("bond must be a Bond")
    if not isinstance(curve, YieldCurve):
        raise TypeError("curve must be a YieldCurve")
    _validate_bump_size(bump_size)

    base_price = price_bond_from_curve(bond, curve)
    if not base_price.is_finite() or base_price <= Decimal("0"):
        raise ValueError(
            f"Base dirty price must be finite and positive (got {base_price})"
        )

    node_results: list[KeyRateDurationNode] = []
    for index, point in enumerate(curve.points):
        up_curve = _build_bumped_curve(curve, shift=bump_size, node_index=index)
        down_curve = _build_bumped_curve(curve, shift=-bump_size, node_index=index)

        up_price = _price_bumped_curve(
            bond,
            up_curve,
            context_label=f"node tenor={point.tenor_years}, upward bump",
        )
        down_price = _price_bumped_curve(
            bond,
            down_curve,
            context_label=f"node tenor={point.tenor_years}, downward bump",
        )

        krd, node_dv01 = _compute_central_sensitivities(
            base_price,
            up_price,
            down_price,
            bump_size,
        )
        node_results.append(
            KeyRateDurationNode(
                tenor_years=point.tenor_years,
                base_zero_rate=point.zero_rate,
                up_price=up_price,
                down_price=down_price,
                key_rate_duration=krd,
                key_rate_dv01=node_dv01,
            )
        )

    total_krd = sum((n.key_rate_duration for n in node_results), Decimal("0"))
    total_dv01 = sum((n.key_rate_dv01 for n in node_results), Decimal("0"))

    return KeyRateDurationResult(
        curve_id=curve.curve_id,
        base_price=base_price,
        bump_size=bump_size,
        nodes=node_results,
        total_key_rate_duration=total_krd,
        total_node_dv01=total_dv01,
    )


def calculate_curve_dv01(
    bond: Bond,
    curve: YieldCurve,
    bump_size: Decimal = Decimal("0.0001"),
) -> CurveDV01Result:
    """Calculate parallel yield-curve duration and DV01 via bump-and-revalue.

    Shifts all nodes on ``curve`` simultaneously by ``+bump_size`` and
    ``-bump_size`` while preserving all curve properties, interpolation, and
    extrapolation policies:
    - ``parallel_duration = -(P_up - P_down) / (2 * P_base * bump_size)``
    - ``curve_dv01 = -(P_up - P_down) / (2 * bump_size) * Decimal("0.0001")``
      (positive magnitude for a standard long bond position, normalized to a
      +1 bp parallel upward rate shift regardless of ``bump_size``).
    """
    if not isinstance(bond, Bond):
        raise TypeError("bond must be a Bond")
    if not isinstance(curve, YieldCurve):
        raise TypeError("curve must be a YieldCurve")
    _validate_bump_size(bump_size)

    base_price = price_bond_from_curve(bond, curve)
    if not base_price.is_finite() or base_price <= Decimal("0"):
        raise ValueError(
            f"Base dirty price must be finite and positive (got {base_price})"
        )

    up_curve = _build_bumped_curve(curve, shift=bump_size, node_index=None)
    down_curve = _build_bumped_curve(curve, shift=-bump_size, node_index=None)

    up_price = _price_bumped_curve(
        bond,
        up_curve,
        context_label="parallel upward shift",
    )
    down_price = _price_bumped_curve(
        bond,
        down_curve,
        context_label="parallel downward shift",
    )

    parallel_duration, curve_dv01 = _compute_central_sensitivities(
        base_price,
        up_price,
        down_price,
        bump_size,
    )

    return CurveDV01Result(
        curve_id=curve.curve_id,
        base_price=base_price,
        bump_size=bump_size,
        up_price=up_price,
        down_price=down_price,
        parallel_duration=parallel_duration,
        curve_dv01=curve_dv01,
    )
