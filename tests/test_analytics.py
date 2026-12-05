from datetime import date
from decimal import Decimal

import pytest

from bondforge.cashflows.generator import generate_cashflows
from bondforge.conventions.calendars import BusinessDayConvention, HolidayCalendar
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
from bondforge.pricing.analytics import (
    MAX_SEARCH_YIELD,
    MIN_SEARCH_YIELD,
    BondRiskMetrics,
    calculate_convexity,
    calculate_dv01,
    calculate_macaulay_duration,
    calculate_modified_duration,
    calculate_risk_metrics,
    calculate_ytm,
)
from bondforge.pricing.bond_pricer import FREQUENCY_MAP, price_bond
from bondforge.pricing.price_conventions import (
    calculate_clean_price,
    calculate_dirty_price,
)


def _make_bond(**overrides) -> Bond:
    params = dict(
        bond_id="YTM-001",
        issuer="ABC Corporation",
        face_value=Decimal("10000"),
        coupon_rate=Decimal("0.08"),
        issue_date=date(2024, 1, 1),
        maturity_date=date(2026, 1, 1),
        settlement_date=date(2024, 1, 1),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_365_FIXED,
    )
    params.update(overrides)
    return Bond(**params)


@pytest.mark.parametrize(
    "frequency",
    [
        CouponFrequency.ANNUAL,
        CouponFrequency.SEMIANNUAL,
        CouponFrequency.QUARTERLY,
        CouponFrequency.MONTHLY,
    ],
)
@pytest.mark.parametrize(
    "true_yield",
    [
        Decimal("0"),
        Decimal("0.03"),
        Decimal("0.08"),
        Decimal("0.15"),
        Decimal("2.50"),
    ],
)
def test_ytm_round_trip_across_frequencies_and_yields(
    frequency: CouponFrequency,
    true_yield: Decimal,
):
    bond = _make_bond(coupon_frequency=frequency)
    dirty_price = price_bond(bond, true_yield)

    tolerance = Decimal("1e-8")
    solved_ytm = calculate_ytm(bond, dirty_price, tolerance=tolerance)

    assert abs(price_bond(bond, solved_ytm) - dirty_price) <= tolerance
    assert abs(solved_ytm - true_yield) < Decimal("1e-10")


def test_ytm_clean_to_dirty_workflow():
    bond = _make_bond(settlement_date=date(2024, 8, 15))
    true_yield = Decimal("0.095")
    dirty_price = price_bond(bond, true_yield)
    accrued = calculate_accrued_interest(bond)
    clean_price = calculate_clean_price(dirty_price, accrued)

    reconstructed_dirty = calculate_dirty_price(clean_price, accrued)
    solved_ytm = calculate_ytm(bond, reconstructed_dirty)

    assert abs(price_bond(bond, solved_ytm) - reconstructed_dirty) <= Decimal("1e-8")
    assert abs(solved_ytm - true_yield) < Decimal("1e-10")


def test_ytm_settlement_day_count_and_zero_coupon_coverage():
    # 1. Coupon-date settlement
    coupon_bond = _make_bond(settlement_date=date(2024, 7, 1))
    target = price_bond(coupon_bond, Decimal("0.0725"))
    assert abs(calculate_ytm(coupon_bond, target) - Decimal("0.0725")) < Decimal("1e-10")

    # 2. Fractional mid-period settlement with ACT/360
    act360_bond = _make_bond(
        settlement_date=date(2024, 8, 15),
        day_count=DayCountConvention.ACT_360,
    )
    target_360 = price_bond(act360_bond, Decimal("0.11"))
    assert abs(calculate_ytm(act360_bond, target_360) - Decimal("0.11")) < Decimal("1e-10")

    # 3. One day before maturity boundary
    near_maturity = _make_bond(
        maturity_date=date(2025, 1, 1),
        settlement_date=date(2024, 12, 31),
    )
    target_near = price_bond(near_maturity, Decimal("0.06"))
    assert abs(calculate_ytm(near_maturity, target_near) - Decimal("0.06")) < Decimal("1e-8")

    # 4. Zero-coupon bond (coupon_rate=0)
    zero_coupon = _make_bond(coupon_rate=Decimal("0"), settlement_date=date(2024, 8, 15))
    target_zc = price_bond(zero_coupon, Decimal("0.05"))
    assert abs(calculate_ytm(zero_coupon, target_zc) - Decimal("0.05")) < Decimal("1e-10")


def test_ytm_compatible_with_advanced_schedules():
    # EOM + short first stub + Modified Following + holiday calendar
    calendar = HolidayCalendar(holidays=frozenset({date(2024, 9, 2)}))
    bond = _make_bond(
        issue_date=date(2024, 4, 15),
        maturity_date=date(2025, 2, 28),
        settlement_date=date(2024, 6, 15),
        end_of_month=True,
        stub_convention=StubConvention.SHORT_FIRST,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        holiday_calendar=calendar,
    )

    true_yield = Decimal("0.0875")
    dirty_price = price_bond(bond, true_yield)
    solved_ytm = calculate_ytm(bond, dirty_price)

    assert abs(price_bond(bond, solved_ytm) - dirty_price) <= Decimal("1e-8")
    assert abs(solved_ytm - true_yield) < Decimal("1e-10")


@pytest.mark.parametrize(
    "frequency",
    [
        CouponFrequency.ANNUAL,
        CouponFrequency.SEMIANNUAL,
        CouponFrequency.QUARTERLY,
        CouponFrequency.MONTHLY,
    ],
)
@pytest.mark.parametrize("neg_yield", [Decimal("-0.02"), Decimal("-0.50")])
def test_ytm_recovers_negative_yields_within_domain(
    frequency: CouponFrequency,
    neg_yield: Decimal,
):
    bond = _make_bond(
        coupon_frequency=frequency,
        settlement_date=date(2024, 8, 15),
    )
    dirty_price = price_bond(bond, neg_yield)
    solved_ytm = calculate_ytm(bond, dirty_price)

    assert solved_ytm > Decimal("-1")
    assert abs(solved_ytm - neg_yield) <= Decimal("1e-10")
    assert abs(price_bond(bond, solved_ytm) - dirty_price) <= Decimal("1e-8")


@pytest.mark.parametrize(
    "frequency",
    [
        CouponFrequency.SEMIANNUAL,
        CouponFrequency.QUARTERLY,
        CouponFrequency.MONTHLY,
    ],
)
def test_ytm_no_solution_in_domain_for_sub_annual_frequencies(
    frequency: CouponFrequency,
):
    bond = _make_bond(coupon_frequency=frequency)
    limiting_price = price_bond(bond, Decimal("-1"))

    # At or above limiting price as annual_yield -> -1+, no yield > -1 exists
    with pytest.raises(ValueError, match="No solution within the supported yield domain"):
        calculate_ytm(bond, limiting_price)

    with pytest.raises(ValueError, match="No solution within the supported yield domain"):
        calculate_ytm(bond, limiting_price + Decimal("100"))


def test_ytm_unable_to_bracket_within_search_limits():
    # 1. SEMIANNUAL: price strictly between P(MIN_SEARCH_YIELD) and P(-1)
    semi_bond = _make_bond(
        maturity_date=date(2025, 1, 1),
        settlement_date=date(2024, 7, 1),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
    )
    price_at_min = price_bond(semi_bond, MIN_SEARCH_YIELD)
    price_at_neg_one = price_bond(semi_bond, Decimal("-1"))
    between_price = (price_at_min + price_at_neg_one) / Decimal("2")
    assert price_at_min < between_price < price_at_neg_one

    with pytest.raises(
        ValueError, match="Unable to establish a bracket within the configured search limits"
    ):
        calculate_ytm(semi_bond, between_price)

    # 2. ANNUAL: unbounded as y -> -1+, so prices above P(MIN_SEARCH_YIELD) breach search limit
    annual_bond = _make_bond(
        maturity_date=date(2025, 1, 1),
        settlement_date=date(2024, 1, 1),
        coupon_frequency=CouponFrequency.ANNUAL,
    )
    annual_price_at_min = price_bond(annual_bond, MIN_SEARCH_YIELD)
    with pytest.raises(
        ValueError, match="Unable to establish a bracket within the configured search limits"
    ):
        calculate_ytm(annual_bond, annual_price_at_min + Decimal("1"))

    # 3. Upper search limit breached when price is below P(MAX_SEARCH_YIELD)
    price_at_max = price_bond(annual_bond, MAX_SEARCH_YIELD)
    with pytest.raises(
        ValueError, match="Unable to establish a bracket within the configured search limits"
    ):
        calculate_ytm(annual_bond, price_at_max / Decimal("2"))


def test_ytm_numerical_precision_exhausted_error():
    bond = _make_bond(settlement_date=date(2024, 8, 15))
    # Arbitrary price whose exact YTM cannot be represented in 28-digit Decimal,
    # so 1e-35 price tolerance is unattainable before Decimal midpoint stalls.
    dirty_price = Decimal("9912.3456789")

    with pytest.raises(ValueError, match="Numerical precision exhausted"):
        calculate_ytm(
            bond,
            dirty_price,
            tolerance=Decimal("1e-35"),
            max_iterations=200,
        )


def test_ytm_max_iterations_failure():
    bond = _make_bond(settlement_date=date(2024, 8, 15))
    dirty_price = price_bond(bond, Decimal("0.0912345"))

    with pytest.raises(ValueError, match="failed to converge within 3 iterations"):
        calculate_ytm(
            bond,
            dirty_price,
            tolerance=Decimal("1e-10"),
            max_iterations=3,
        )


@pytest.mark.parametrize(
    "bad_price",
    [Decimal("0"), Decimal("-100"), Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")],
)
def test_ytm_invalid_target_price_raises_value_error(bad_price: Decimal):
    bond = _make_bond()
    with pytest.raises(ValueError):
        calculate_ytm(bond, bad_price)


@pytest.mark.parametrize(
    "bad_tol",
    [Decimal("0"), Decimal("-1e-8"), Decimal("NaN"), Decimal("Infinity")],
)
def test_ytm_invalid_tolerance_raises_value_error(bad_tol: Decimal):
    bond = _make_bond()
    with pytest.raises(ValueError):
        calculate_ytm(bond, Decimal("10000"), tolerance=bad_tol)


def test_ytm_invalid_types_and_max_iterations():
    bond = _make_bond()
    with pytest.raises(TypeError, match="Bond"):
        calculate_ytm("not-a-bond", Decimal("10000"))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        calculate_ytm(bond, 10000.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        calculate_ytm(bond, True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        calculate_ytm(bond, Decimal("10000"), tolerance=1e-8)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        calculate_ytm(bond, Decimal("10000"), max_iterations=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        calculate_ytm(bond, Decimal("10000"), max_iterations=0)


@pytest.mark.parametrize(
    "frequency",
    [
        CouponFrequency.ANNUAL,
        CouponFrequency.SEMIANNUAL,
        CouponFrequency.QUARTERLY,
        CouponFrequency.MONTHLY,
    ],
)
@pytest.mark.parametrize(
    "annual_yield",
    [
        Decimal("-0.25"),
        Decimal("0"),
        Decimal("0.08"),
        Decimal("0.20"),
    ],
)
def test_risk_metrics_across_frequencies_yields_and_math_invariants(
    frequency: CouponFrequency,
    annual_yield: Decimal,
):
    bond = _make_bond(
        coupon_frequency=frequency,
        settlement_date=date(2024, 8, 15),
    )
    metrics = calculate_risk_metrics(bond, annual_yield)
    assert isinstance(metrics, BondRiskMetrics)

    # Combined output matches price_bond() and individual functions
    assert metrics.dirty_price == price_bond(bond, annual_yield)
    assert metrics.annual_yield == annual_yield
    assert metrics.macaulay_duration == calculate_macaulay_duration(bond, annual_yield)
    assert metrics.modified_duration == calculate_modified_duration(bond, annual_yield)
    assert metrics.convexity == calculate_convexity(bond, annual_yield)
    assert metrics.dv01 == calculate_dv01(bond, annual_yield)

    # Compute final model time to payment in years
    payments_per_year = FREQUENCY_MAP[frequency]
    prev_coupon, next_coupon = find_coupon_period(bond)
    remaining_fraction = Decimal((next_coupon - bond.settlement_date).days) / Decimal(
        (next_coupon - prev_coupon).days
    )
    num_cashflows = len(generate_cashflows(bond))
    final_time_years = (
        remaining_fraction + Decimal(num_cashflows - 1)
    ) / Decimal(payments_per_year)

    discount_base = Decimal("1") + annual_yield / Decimal(payments_per_year)

    # Mathematical invariants
    assert Decimal("0") < metrics.macaulay_duration <= final_time_years
    assert metrics.modified_duration == metrics.macaulay_duration / discount_base
    assert metrics.convexity > Decimal("0")
    assert metrics.dv01 > Decimal("0")
    assert metrics.dv01 == metrics.modified_duration * metrics.dirty_price * Decimal("0.0001")

    if annual_yield > Decimal("0"):
        assert metrics.modified_duration < metrics.macaulay_duration
    elif annual_yield == Decimal("0"):
        assert metrics.modified_duration == metrics.macaulay_duration
    else:
        assert metrics.modified_duration > metrics.macaulay_duration


def test_risk_metrics_zero_coupon_bond():
    bond = _make_bond(
        coupon_rate=Decimal("0"),
        settlement_date=date(2024, 8, 15),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
    )
    annual_yield = Decimal("0.09")
    metrics = calculate_risk_metrics(bond, annual_yield)

    # Zero-coupon bond has only 1 cash flow (principal at maturity):
    # Macaulay duration equals exact model time to payment in years.
    prev_coupon, next_coupon = find_coupon_period(bond)
    remaining_fraction = Decimal((next_coupon - bond.settlement_date).days) / Decimal(
        (next_coupon - prev_coupon).days
    )
    num_periods = len(generate_cashflows(bond))
    expected_macaulay = (remaining_fraction + Decimal(num_periods - 1)) / Decimal("2")

    assert metrics.macaulay_duration == expected_macaulay
    assert metrics.modified_duration == expected_macaulay / Decimal("1.045")
    assert metrics.convexity > Decimal("0")
    assert metrics.dv01 > Decimal("0")


def test_risk_metrics_near_maturity_and_negative_periodic_domain():
    # Near-maturity bond (1 day remaining)
    near_maturity = _make_bond(
        maturity_date=date(2025, 1, 1),
        settlement_date=date(2024, 12, 31),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
    )
    metrics_near = calculate_risk_metrics(near_maturity, Decimal("0.08"))
    expected_time = (Decimal("1") / Decimal("184")) / Decimal("2")
    assert metrics_near.macaulay_duration == expected_time
    assert metrics_near.convexity > Decimal("0")
    assert metrics_near.dv01 > Decimal("0")

    # Negative yield below -1 yet valid for SEMIANNUAL (1 + (-1.5)/2 = 0.25 > 0)
    metrics_neg = calculate_risk_metrics(near_maturity, Decimal("-1.5"))
    assert metrics_neg.modified_duration == metrics_neg.macaulay_duration / Decimal("0.25")
    assert metrics_neg.modified_duration > metrics_neg.macaulay_duration


def test_risk_metrics_irregular_stub_schedules():
    calendar = HolidayCalendar(holidays=frozenset({date(2024, 9, 2)}))
    stub_first = _make_bond(
        issue_date=date(2024, 4, 15),
        maturity_date=date(2025, 2, 28),
        settlement_date=date(2024, 6, 15),
        end_of_month=True,
        stub_convention=StubConvention.SHORT_FIRST,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        holiday_calendar=calendar,
    )
    stub_long_final = _make_bond(
        issue_date=date(2024, 1, 1),
        maturity_date=date(2025, 10, 1),
        settlement_date=date(2025, 4, 1),
        stub_convention=StubConvention.LONG_FINAL,
    )

    for bond in (stub_first, stub_long_final):
        metrics = calculate_risk_metrics(bond, Decimal("0.085"))
        assert metrics.dirty_price == price_bond(bond, Decimal("0.085"))
        assert metrics.macaulay_duration > Decimal("0")
        assert metrics.modified_duration < metrics.macaulay_duration
        assert metrics.convexity > Decimal("0")
        assert metrics.dv01 > Decimal("0")


@pytest.mark.parametrize(
    "frequency",
    [
        CouponFrequency.ANNUAL,
        CouponFrequency.SEMIANNUAL,
        CouponFrequency.QUARTERLY,
        CouponFrequency.MONTHLY,
    ],
)
@pytest.mark.parametrize(
    "annual_yield",
    [
        Decimal("-0.10"),
        Decimal("0"),
        Decimal("0.085"),
    ],
)
def test_risk_metrics_match_central_finite_differences(
    frequency: CouponFrequency,
    annual_yield: Decimal,
):
    bond = _make_bond(
        coupon_frequency=frequency,
        settlement_date=date(2024, 8, 15),
    )
    metrics = calculate_risk_metrics(bond, annual_yield)

    # First-order central finite difference with dy = 1e-6
    dy_first = Decimal("1e-6")
    p0 = price_bond(bond, annual_yield)
    p_up = price_bond(bond, annual_yield + dy_first)
    p_down = price_bond(bond, annual_yield - dy_first)

    fd_dp_dy = (p_up - p_down) / (Decimal("2") * dy_first)
    fd_modified_duration = -fd_dp_dy / p0
    fd_dv01 = -fd_dp_dy * Decimal("0.0001")

    assert abs(metrics.modified_duration - fd_modified_duration) < Decimal("1e-8")
    assert abs(metrics.dv01 - fd_dv01) < Decimal("1e-6")

    # 1 bp actual finite-difference DV01 check
    bp = Decimal("0.0001")
    one_bp_drop = (price_bond(bond, annual_yield - bp) - price_bond(bond, annual_yield + bp)) / Decimal("2")
    assert abs(metrics.dv01 - one_bp_drop) < Decimal("1e-4")

    # Second-order central finite difference with dy = 1e-5
    dy_second = Decimal("1e-5")
    p_up2 = price_bond(bond, annual_yield + dy_second)
    p_down2 = price_bond(bond, annual_yield - dy_second)
    fd_convexity = (p_up2 - Decimal("2") * p0 + p_down2) / ((dy_second ** 2) * p0)

    assert abs(metrics.convexity - fd_convexity) < Decimal("1e-5")


@pytest.mark.parametrize(
    "bad_yield",
    [
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
        Decimal("-2.0"),  # periodic_yield == -1.0 for SEMIANNUAL
        Decimal("-2.5"),  # periodic_yield < -1.0 for SEMIANNUAL
    ],
)
def test_risk_metrics_invalid_yields_and_discount_bases(bad_yield: Decimal):
    bond = _make_bond(settlement_date=date(2024, 8, 15))
    for fn in (
        calculate_risk_metrics,
        calculate_macaulay_duration,
        calculate_modified_duration,
        calculate_convexity,
        calculate_dv01,
    ):
        with pytest.raises(ValueError):
            fn(bond, bad_yield)


def test_risk_metrics_invalid_types_and_unsupported_frequency():
    bond = _make_bond()
    for bad_input in (0.08, True, "0.08"):
        with pytest.raises(TypeError):
            calculate_risk_metrics(bond, bad_input)  # type: ignore[arg-type]

    bad_freq_bond = Bond.model_construct(
        bond_id="BAD-FREQ",
        issuer="ABC",
        face_value=Decimal("10000"),
        coupon_rate=Decimal("0.08"),
        issue_date=date(2024, 1, 1),
        maturity_date=date(2025, 1, 1),
        settlement_date=date(2024, 1, 1),
        coupon_frequency="weekly",
        day_count=DayCountConvention.ACT_365_FIXED,
        currency="INR",
    )
    with pytest.raises(ValueError, match="Unsupported coupon frequency"):
        calculate_risk_metrics(bad_freq_bond, Decimal("0.08"))
