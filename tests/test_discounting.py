from datetime import date
from decimal import Decimal, localcontext
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from bondforge.conventions.calendars import BusinessDayConvention, HolidayCalendar
from bondforge.conventions.day_count import year_fraction
from bondforge.models.bond import (
    Bond,
    CouponFrequency,
    DayCountConvention,
    StubConvention,
)
from bondforge.models.yield_curve import (
    CompoundingConvention,
    CurveDV01Result,
    CurvePricingResult,
    DiscountFactor,
    ExtrapolationPolicy,
    ForwardRate,
    InterpolationMethod,
    KeyRateDurationNode,
    KeyRateDurationResult,
    YieldCurve,
    YieldCurvePoint,
)
from bondforge.pricing.accrued_interest import calculate_accrued_interest
from bondforge.pricing.analytics import (
    calculate_dv01 as calculate_ytm_dv01,
    calculate_modified_duration as calculate_ytm_modified_duration,
)
from bondforge.pricing.bond_pricer import price_bond
import bondforge.pricing.discounting as discounting_module
from bondforge.pricing.discounting import (
    MIN_BUMP_SIZE,
    calculate_curve_dv01,
    calculate_discount_factor,
    calculate_forward_rate,
    calculate_key_rate_durations,
    discount_factor_for_tenor,
    interpolate_zero_rate,
    price_bond_from_curve,
    price_bond_from_curve_detailed,
)


def _make_bond(**overrides) -> Bond:
    params = dict(
        bond_id="CURVE-BOND-001",
        issuer="ABC Corporation",
        face_value=Decimal("10000"),
        coupon_rate=Decimal("0.08"),
        issue_date=date(2025, 1, 1),
        maturity_date=date(2027, 1, 1),
        settlement_date=date(2025, 1, 1),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_365_FIXED,
        currency="INR",
    )
    params.update(overrides)
    return Bond(**params)


def _make_curve(**overrides) -> YieldCurve:
    params = dict(
        curve_id="INR-ZERO-2025",
        currency="INR",
        as_of_date=date(2025, 1, 1),
        day_count=DayCountConvention.ACT_365_FIXED,
        compounding=CompoundingConvention.CONTINUOUS,
        interpolation=InterpolationMethod.LINEAR,
        extrapolation=ExtrapolationPolicy.REJECT,
        points=[
            YieldCurvePoint(tenor_years=Decimal("0.5"), zero_rate=Decimal("0.06")),
            YieldCurvePoint(tenor_years=Decimal("1"), zero_rate=Decimal("0.07")),
            YieldCurvePoint(tenor_years=Decimal("2"), zero_rate=Decimal("0.08")),
        ],
    )
    params.update(overrides)
    return YieldCurve(**params)


def test_discount_factors_all_compounding_conventions():
    t = Decimal("2")
    z = Decimal("0.08")

    # CONTINUOUS: exp(-0.08 * 2)
    df_cont = calculate_discount_factor(z, t, CompoundingConvention.CONTINUOUS)
    assert df_cont == Decimal("-0.16").exp()

    # ANNUAL: (1.08)^(-2)
    df_ann = calculate_discount_factor(z, t, CompoundingConvention.ANNUAL)
    assert abs(df_ann - (Decimal("1") / (Decimal("1.08") ** 2))) < Decimal("1e-24")

    # SEMIANNUAL: (1.04)^(-4)
    df_semi = calculate_discount_factor(z, t, CompoundingConvention.SEMIANNUAL)
    assert abs(df_semi - (Decimal("1") / (Decimal("1.04") ** 4))) < Decimal("1e-24")

    assert df_cont < df_semi < df_ann


def test_zero_and_negative_zero_rates_within_valid_domains():
    # Zero rate -> DF == 1 across all compounding conventions
    for conv in CompoundingConvention:
        assert calculate_discount_factor(Decimal("0"), Decimal("3"), conv) == Decimal("1")

    # Negative rates
    df_cont_neg = calculate_discount_factor(
        Decimal("-1.5"), Decimal("1"), CompoundingConvention.CONTINUOUS
    )
    assert df_cont_neg == Decimal("1.5").exp()

    df_ann_neg = calculate_discount_factor(
        Decimal("-0.05"), Decimal("1"), CompoundingConvention.ANNUAL
    )
    assert df_ann_neg == Decimal("1") / Decimal("0.95")

    df_semi_neg = calculate_discount_factor(
        Decimal("-1.5"), Decimal("1"), CompoundingConvention.SEMIANNUAL
    )
    # (1 - 0.75)^(-2) = 0.25^(-2) = 16
    assert df_semi_neg == Decimal("16")

    # Invalid discount bases for discrete compounding
    with pytest.raises(ValueError, match="ANNUAL"):
        calculate_discount_factor(Decimal("-1"), Decimal("1"), CompoundingConvention.ANNUAL)
    with pytest.raises(ValueError, match="SEMIANNUAL"):
        calculate_discount_factor(Decimal("-2"), Decimal("1"), CompoundingConvention.SEMIANNUAL)


def test_zero_and_negative_tenor_handling():
    # Zero tenor returns exact 1 directly
    for conv in CompoundingConvention:
        assert calculate_discount_factor(Decimal("0.07"), Decimal("0"), conv) == Decimal("1")

    # Zero tenor works on both REJECT and FLAT curves even when first point > 0
    for policy in (ExtrapolationPolicy.REJECT, ExtrapolationPolicy.FLAT):
        curve = _make_curve(extrapolation=policy)
        df_zero = discount_factor_for_tenor(curve, Decimal("0"))
        assert df_zero.tenor_years == Decimal("0")
        assert df_zero.zero_rate == Decimal("0")
        assert df_zero.discount_factor == Decimal("1")

    # Negative and non-Decimal tenors are rejected
    flat_curve = _make_curve(extrapolation=ExtrapolationPolicy.FLAT)
    with pytest.raises(ValueError, match="negative"):
        calculate_discount_factor(Decimal("0.07"), Decimal("-0.1"), CompoundingConvention.CONTINUOUS)
    with pytest.raises(ValueError, match="negative"):
        discount_factor_for_tenor(flat_curve, Decimal("-0.1"))
    with pytest.raises(TypeError):
        discount_factor_for_tenor(flat_curve, 0.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        discount_factor_for_tenor(flat_curve, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        discount_factor_for_tenor(flat_curve, Decimal("NaN"))


def test_exact_knot_lookup_and_linear_interpolation():
    curve = _make_curve()

    # Exact knots
    assert interpolate_zero_rate(curve, Decimal("0.5")) == Decimal("0.06")
    assert interpolate_zero_rate(curve, Decimal("1")) == Decimal("0.07")
    assert interpolate_zero_rate(curve, Decimal("2")) == Decimal("0.08")

    # Linear interpolation at midpoint and quarter point
    assert interpolate_zero_rate(curve, Decimal("0.75")) == Decimal("0.065")
    assert interpolate_zero_rate(curve, Decimal("1.25")) == Decimal("0.0725")

    df_entry = discount_factor_for_tenor(curve, Decimal("1.5"))
    assert isinstance(df_entry, DiscountFactor)
    assert df_entry.zero_rate == Decimal("0.075")
    assert df_entry.discount_factor == Decimal("-0.1125").exp()


def test_extrapolation_policies_and_single_point_curves():
    reject_curve = _make_curve(extrapolation=ExtrapolationPolicy.REJECT)
    with pytest.raises(ValueError, match="below minimum"):
        interpolate_zero_rate(reject_curve, Decimal("0.25"))
    with pytest.raises(ValueError, match="exceeds maximum"):
        interpolate_zero_rate(reject_curve, Decimal("3"))

    flat_curve = _make_curve(extrapolation=ExtrapolationPolicy.FLAT)
    assert interpolate_zero_rate(flat_curve, Decimal("0.1")) == Decimal("0.06")
    assert interpolate_zero_rate(flat_curve, Decimal("5")) == Decimal("0.08")

    # Single-point curves
    single_pt = [YieldCurvePoint(tenor_years=Decimal("1"), zero_rate=Decimal("0.065"))]
    single_reject = _make_curve(points=single_pt, extrapolation=ExtrapolationPolicy.REJECT)
    assert interpolate_zero_rate(single_reject, Decimal("1")) == Decimal("0.065")
    with pytest.raises(ValueError):
        interpolate_zero_rate(single_reject, Decimal("0.5"))
    with pytest.raises(ValueError):
        interpolate_zero_rate(single_reject, Decimal("2"))

    single_flat = _make_curve(points=single_pt, extrapolation=ExtrapolationPolicy.FLAT)
    assert interpolate_zero_rate(single_flat, Decimal("0")) == Decimal("0.065")
    assert interpolate_zero_rate(single_flat, Decimal("0.25")) == Decimal("0.065")
    assert interpolate_zero_rate(single_flat, Decimal("10")) == Decimal("0.065")


def test_curve_validation_rejects_bad_points_duplicates_unsorted_and_types():
    # Empty points rejected
    with pytest.raises(ValidationError):
        _make_curve(points=[])

    # Non-positive tenor rejected
    with pytest.raises(ValidationError):
        YieldCurvePoint(tenor_years=Decimal("0"), zero_rate=Decimal("0.05"))
    with pytest.raises(ValidationError):
        YieldCurvePoint(tenor_years=Decimal("-1"), zero_rate=Decimal("0.05"))

    # Float and bool rejected
    with pytest.raises(ValidationError, match="Float inputs are not permitted"):
        YieldCurvePoint(tenor_years=1.0, zero_rate=Decimal("0.05"))  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="Boolean"):
        YieldCurvePoint(tenor_years=True, zero_rate=Decimal("0.05"))  # type: ignore[arg-type]

    # NaN / Infinity rejected
    for non_finite in (Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")):
        with pytest.raises(ValidationError):
            YieldCurvePoint(tenor_years=Decimal("1"), zero_rate=non_finite)
        with pytest.raises(ValueError):
            calculate_discount_factor(non_finite, Decimal("1"), CompoundingConvention.CONTINUOUS)

    # Duplicate tenors rejected
    with pytest.raises(ValidationError, match="Duplicate curve tenor"):
        _make_curve(
            points=[
                YieldCurvePoint(tenor_years=Decimal("1"), zero_rate=Decimal("0.06")),
                YieldCurvePoint(tenor_years=Decimal("1"), zero_rate=Decimal("0.07")),
            ]
        )

    # Unsorted tenors rejected without silent reordering
    with pytest.raises(ValidationError, match="strictly sorted in ascending"):
        _make_curve(
            points=[
                YieldCurvePoint(tenor_years=Decimal("2"), zero_rate=Decimal("0.07")),
                YieldCurvePoint(tenor_years=Decimal("1"), zero_rate=Decimal("0.06")),
            ]
        )

    # Discrete compounding rate domain checked on curve points
    with pytest.raises(ValidationError, match="ANNUAL compounding"):
        _make_curve(
            compounding=CompoundingConvention.ANNUAL,
            points=[YieldCurvePoint(tenor_years=Decimal("1"), zero_rate=Decimal("-1"))],
        )
    with pytest.raises(ValidationError, match="SEMIANNUAL compounding"):
        _make_curve(
            compounding=CompoundingConvention.SEMIANNUAL,
            points=[YieldCurvePoint(tenor_years=Decimal("1"), zero_rate=Decimal("-2"))],
        )


def test_curve_pricing_validation_currency_date_and_no_cashflows():
    bond = _make_bond(settlement_date=date(2025, 1, 1), currency="INR")
    curve_usd = _make_curve(currency="USD", extrapolation=ExtrapolationPolicy.FLAT)
    with pytest.raises(ValueError, match="Currency mismatch"):
        price_bond_from_curve(bond, curve_usd)

    curve_wrong_date = _make_curve(
        as_of_date=date(2025, 1, 2),
        extrapolation=ExtrapolationPolicy.FLAT,
    )
    with pytest.raises(ValueError, match="Valuation date mismatch"):
        price_bond_from_curve(bond, curve_wrong_date)

    # Bypassed Bond at maturity has no remaining cash flows
    at_maturity = Bond.model_construct(
        bond_id="NO-CF",
        issuer="ABC",
        face_value=Decimal("10000"),
        coupon_rate=Decimal("0.08"),
        issue_date=date(2025, 1, 1),
        maturity_date=date(2027, 1, 1),
        settlement_date=date(2027, 1, 1),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_365_FIXED,
        currency="INR",
    )
    curve_at_mat = _make_curve(
        as_of_date=date(2027, 1, 1),
        extrapolation=ExtrapolationPolicy.FLAT,
    )
    with pytest.raises(ValueError, match="No remaining cash flows"):
        price_bond_from_curve(at_maturity, curve_at_mat)


def test_curve_pricing_detailed_consistency_and_adjusted_dates():
    # 2025-06-01 is Sunday, 2025-12-01 is Monday; 2026-06-01 is Monday
    # 2025-06-02 holiday -> first coupon shifts to 2025-06-03
    cal = HolidayCalendar(holidays=frozenset({date(2025, 6, 2)}))
    bond = _make_bond(
        issue_date=date(2024, 12, 1),
        maturity_date=date(2026, 6, 1),
        settlement_date=date(2025, 2, 15),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        business_day_convention=BusinessDayConvention.FOLLOWING,
        holiday_calendar=cal,
    )
    curve = _make_curve(
        as_of_date=date(2025, 2, 15),
        compounding=CompoundingConvention.CONTINUOUS,
        extrapolation=ExtrapolationPolicy.FLAT,
    )

    simple_dirty = price_bond_from_curve(bond, curve)
    detailed = price_bond_from_curve_detailed(bond, curve)

    assert isinstance(detailed, CurvePricingResult)
    assert detailed.dirty_price == simple_dirty
    assert detailed.accrued_interest == calculate_accrued_interest(bond)
    assert detailed.dirty_price == detailed.clean_price + detailed.accrued_interest

    # First payment date must be adjusted to 2025-06-03, and tenor must use 2025-06-03
    assert detailed.cashflows[0].payment_date == date(2025, 6, 3)
    assert detailed.cashflows[0].tenor_years == year_fraction(
        date(2025, 2, 15),
        date(2025, 6, 3),
        curve.day_count,
    )
    for cf in detailed.cashflows:
        assert cf.discount_factor > Decimal("0")
        assert cf.present_value == cf.cashflow_amount * cf.discount_factor


def test_curve_pricing_short_first_and_long_final_stubs():
    short_first = _make_bond(
        issue_date=date(2025, 4, 1),
        maturity_date=date(2026, 7, 1),
        settlement_date=date(2025, 5, 1),
        stub_convention=StubConvention.SHORT_FIRST,
    )
    long_final = _make_bond(
        issue_date=date(2025, 1, 1),
        maturity_date=date(2026, 10, 1),
        settlement_date=date(2025, 5, 1),
        stub_convention=StubConvention.LONG_FINAL,
    )

    curve = _make_curve(
        as_of_date=date(2025, 5, 1),
        extrapolation=ExtrapolationPolicy.FLAT,
    )

    for bond in (short_first, long_final):
        res = price_bond_from_curve_detailed(bond, curve)
        assert res.dirty_price == price_bond_from_curve(bond, curve)
        assert res.dirty_price > Decimal("0")
        assert all(cf.discount_factor > Decimal("0") for cf in res.cashflows)


def test_flat_curve_comparison_against_single_ytm_pricer():
    # 1. Exact convention alignment: non-leap ANNUAL ACT/365F bond (365 days/year)
    #    priced on flat ANNUAL ACT/365F curve at z == annual_yield.
    annual_bond = _make_bond(
        issue_date=date(2025, 1, 1),
        maturity_date=date(2027, 1, 1),
        settlement_date=date(2025, 1, 1),
        coupon_frequency=CouponFrequency.ANNUAL,
        day_count=DayCountConvention.ACT_365_FIXED,
    )
    flat_annual_curve = _make_curve(
        as_of_date=date(2025, 1, 1),
        day_count=DayCountConvention.ACT_365_FIXED,
        compounding=CompoundingConvention.ANNUAL,
        extrapolation=ExtrapolationPolicy.FLAT,
        points=[YieldCurvePoint(tenor_years=Decimal("1"), zero_rate=Decimal("0.08"))],
    )
    ytm_price_annual = price_bond(annual_bond, Decimal("0.08"))
    curve_price_annual = price_bond_from_curve(annual_bond, flat_annual_curve)
    assert abs(curve_price_annual - ytm_price_annual) < Decimal("1e-12")

    # 2. SEMIANNUAL bond vs flat SEMIANNUAL curve: slight expected difference
    #    because price_bond() uses equal half-period exponents (1, 2, 3, 4) while
    #    curve pricing maps actual calendar days / 365 (181/365 vs 0.5, etc.).
    semi_bond = _make_bond(
        issue_date=date(2025, 1, 1),
        maturity_date=date(2027, 1, 1),
        settlement_date=date(2025, 1, 1),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_365_FIXED,
    )
    flat_semi_curve = _make_curve(
        as_of_date=date(2025, 1, 1),
        day_count=DayCountConvention.ACT_365_FIXED,
        compounding=CompoundingConvention.SEMIANNUAL,
        extrapolation=ExtrapolationPolicy.FLAT,
        points=[YieldCurvePoint(tenor_years=Decimal("1"), zero_rate=Decimal("0.08"))],
    )
    ytm_price_semi = price_bond(semi_bond, Decimal("0.08"))
    curve_price_semi = price_bond_from_curve(semi_bond, flat_semi_curve)
    assert abs(curve_price_semi - ytm_price_semi) < Decimal("0.25")


@pytest.mark.parametrize(
    "compounding",
    [
        CompoundingConvention.CONTINUOUS,
        CompoundingConvention.ANNUAL,
        CompoundingConvention.SEMIANNUAL,
    ],
)
def test_forward_rate_compounding_conventions_and_df_identity(
    compounding: CompoundingConvention,
):
    curve = _make_curve(compounding=compounding)
    start_tenor = Decimal("0.5")
    end_tenor = Decimal("2")
    delta = end_tenor - start_tenor

    fwd = calculate_forward_rate(curve, start_tenor, end_tenor)
    assert isinstance(fwd, ForwardRate)
    assert fwd.curve_id == curve.curve_id
    assert fwd.start_tenor == start_tenor
    assert fwd.end_tenor == end_tenor
    assert fwd.compounding == compounding

    df1 = discount_factor_for_tenor(curve, start_tenor).discount_factor
    df2 = discount_factor_for_tenor(curve, end_tenor).discount_factor
    df_forward = calculate_discount_factor(fwd.forward_rate, delta, compounding)

    assert abs(df1 * df_forward - df2) < Decimal("1e-24")

    # Closed-form check for CONTINUOUS on exact knots: (z2*t2 - z1*t1) / (t2 - t1)
    if compounding == CompoundingConvention.CONTINUOUS:
        expected_cont = (
            Decimal("0.08") * Decimal("2") - Decimal("0.06") * Decimal("0.5")
        ) / delta
        assert abs(fwd.forward_rate - expected_cont) < Decimal("1e-24")


@pytest.mark.parametrize(
    "compounding",
    [
        CompoundingConvention.CONTINUOUS,
        CompoundingConvention.ANNUAL,
        CompoundingConvention.SEMIANNUAL,
    ],
)
def test_forward_rate_from_zero_start_equals_zero_rate(
    compounding: CompoundingConvention,
):
    # Works under REJECT because start_tenor=0 does not require curve interpolation
    curve = _make_curve(compounding=compounding, extrapolation=ExtrapolationPolicy.REJECT)

    for tenor in (Decimal("0.5"), Decimal("1"), Decimal("1.5"), Decimal("2")):
        fwd = calculate_forward_rate(curve, Decimal("0"), tenor)
        expected_zero = interpolate_zero_rate(curve, tenor)
        assert abs(fwd.forward_rate - expected_zero) < Decimal("1e-24")


def test_forward_rate_positive_zero_and_negative_rates():
    # Flat zero-rate curve -> zero forward rate
    zero_curve = _make_curve(
        points=[
            YieldCurvePoint(tenor_years=Decimal("1"), zero_rate=Decimal("0")),
            YieldCurvePoint(tenor_years=Decimal("2"), zero_rate=Decimal("0")),
        ]
    )
    assert calculate_forward_rate(zero_curve, Decimal("1"), Decimal("2")).forward_rate == Decimal("0")

    # Negative zero rates -> negative forward rate
    neg_curve = _make_curve(
        compounding=CompoundingConvention.CONTINUOUS,
        points=[
            YieldCurvePoint(tenor_years=Decimal("1"), zero_rate=Decimal("-0.02")),
            YieldCurvePoint(tenor_years=Decimal("2"), zero_rate=Decimal("-0.03")),
        ],
    )
    fwd_neg = calculate_forward_rate(neg_curve, Decimal("1"), Decimal("2"))
    # ( (-0.03)*2 - (-0.02)*1 ) / 1 = -0.04
    assert abs(fwd_neg.forward_rate - Decimal("-0.04")) < Decimal("1e-24")

    # Steep upward-sloping curve can imply negative forward under linear zero interpolation (DF2 > DF1)
    steep_curve = _make_curve(
        compounding=CompoundingConvention.ANNUAL,
        points=[
            YieldCurvePoint(tenor_years=Decimal("1"), zero_rate=Decimal("0.10")),
            YieldCurvePoint(tenor_years=Decimal("2"), zero_rate=Decimal("0.01")),
        ],
    )
    fwd_inverted = calculate_forward_rate(steep_curve, Decimal("1"), Decimal("2"))
    assert fwd_inverted.forward_rate < Decimal("0")
    df1 = discount_factor_for_tenor(steep_curve, Decimal("1")).discount_factor
    df2 = discount_factor_for_tenor(steep_curve, Decimal("2")).discount_factor
    df_fwd = calculate_discount_factor(
        fwd_inverted.forward_rate, Decimal("1"), CompoundingConvention.ANNUAL
    )
    assert abs(df1 * df_fwd - df2) < Decimal("1e-24")


def test_forward_rate_knots_interpolated_and_extrapolation_policies():
    reject_curve = _make_curve(extrapolation=ExtrapolationPolicy.REJECT)
    # Exact knots
    fwd_knot = calculate_forward_rate(reject_curve, Decimal("1"), Decimal("2"))
    assert abs(fwd_knot.forward_rate - Decimal("0.09")) < Decimal("1e-24")

    # Interpolated interior tenors
    fwd_interp = calculate_forward_rate(reject_curve, Decimal("0.75"), Decimal("1.5"))
    df1 = discount_factor_for_tenor(reject_curve, Decimal("0.75")).discount_factor
    df2 = discount_factor_for_tenor(reject_curve, Decimal("1.5")).discount_factor
    assert abs(
        df1 * calculate_discount_factor(fwd_interp.forward_rate, Decimal("0.75"), CompoundingConvention.CONTINUOUS)
        - df2
    ) < Decimal("1e-24")

    # Out-of-range under REJECT raises
    with pytest.raises(ValueError, match="below minimum"):
        calculate_forward_rate(reject_curve, Decimal("0.25"), Decimal("1"))
    with pytest.raises(ValueError, match="exceeds maximum"):
        calculate_forward_rate(reject_curve, Decimal("1"), Decimal("3"))

    # Out-of-range under FLAT succeeds using nearest endpoint rate
    flat_curve = _make_curve(extrapolation=ExtrapolationPolicy.FLAT)
    fwd_flat_short = calculate_forward_rate(flat_curve, Decimal("0.1"), Decimal("0.4"))
    assert abs(fwd_flat_short.forward_rate - Decimal("0.06")) < Decimal("1e-24")
    fwd_flat_long = calculate_forward_rate(flat_curve, Decimal("3"), Decimal("5"))
    assert abs(fwd_flat_long.forward_rate - Decimal("0.08")) < Decimal("1e-24")


def test_forward_rate_single_point_curve_behavior():
    pt = [YieldCurvePoint(tenor_years=Decimal("1"), zero_rate=Decimal("0.065"))]

    single_reject = _make_curve(points=pt, extrapolation=ExtrapolationPolicy.REJECT)
    # [0, 1] works because 0 uses DF=1 directly and 1 matches the single knot
    fwd_0_1 = calculate_forward_rate(single_reject, Decimal("0"), Decimal("1"))
    assert abs(fwd_0_1.forward_rate - Decimal("0.065")) < Decimal("1e-24")
    with pytest.raises(ValueError):
        calculate_forward_rate(single_reject, Decimal("0.5"), Decimal("1"))
    with pytest.raises(ValueError):
        calculate_forward_rate(single_reject, Decimal("1"), Decimal("2"))

    single_flat = _make_curve(points=pt, extrapolation=ExtrapolationPolicy.FLAT)
    fwd_flat = calculate_forward_rate(single_flat, Decimal("1.5"), Decimal("4"))
    assert abs(fwd_flat.forward_rate - Decimal("0.065")) < Decimal("1e-24")


def test_forward_rate_validation_errors_and_model_constraints():
    curve = _make_curve(extrapolation=ExtrapolationPolicy.FLAT)

    # Non-YieldCurve
    with pytest.raises(TypeError, match="YieldCurve"):
        calculate_forward_rate("not-a-curve", Decimal("1"), Decimal("2"))  # type: ignore[arg-type]

    # Non-Decimal / bool tenors
    with pytest.raises(TypeError):
        calculate_forward_rate(curve, 0.5, Decimal("1"))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        calculate_forward_rate(curve, Decimal("0.5"), 1.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        calculate_forward_rate(curve, True, Decimal("1"))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        calculate_forward_rate(curve, Decimal("0"), True)  # type: ignore[arg-type]

    # NaN / +-Infinity
    for non_finite in (Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")):
        with pytest.raises(ValueError):
            calculate_forward_rate(curve, non_finite, Decimal("1"))
        with pytest.raises(ValueError):
            calculate_forward_rate(curve, Decimal("0"), non_finite)

    # Negative start_tenor
    with pytest.raises(ValueError, match="negative"):
        calculate_forward_rate(curve, Decimal("-0.5"), Decimal("1"))

    # Equal or reversed tenors
    with pytest.raises(ValueError, match="strictly greater"):
        calculate_forward_rate(curve, Decimal("1"), Decimal("1"))
    with pytest.raises(ValueError, match="strictly greater"):
        calculate_forward_rate(curve, Decimal("2"), Decimal("1"))

    # ForwardRate model validation
    with pytest.raises(ValidationError):
        ForwardRate(
            curve_id="C1",
            start_tenor=Decimal("2"),
            end_tenor=Decimal("1"),
            forward_rate=Decimal("0.05"),
            compounding=CompoundingConvention.CONTINUOUS,
        )
    with pytest.raises(ValidationError, match="Float inputs are not permitted"):
        ForwardRate(
            curve_id="C1",
            start_tenor=Decimal("1"),
            end_tenor=Decimal("2"),
            forward_rate=0.05,  # type: ignore[arg-type]
            compounding=CompoundingConvention.CONTINUOUS,
        )


def test_forward_rate_rejects_invalid_discount_factors_and_arithmetic_failures(
    monkeypatch: pytest.MonkeyPatch,
):
    curve = _make_curve(extrapolation=ExtrapolationPolicy.FLAT)

    # Non-positive / non-finite discount factor returned by helper
    for bad_df in (Decimal("0"), Decimal("-0.5"), Decimal("NaN"), Decimal("Infinity")):
        def fake_bad_df(_curve: YieldCurve, tenor: Decimal):
            if tenor == Decimal("1"):
                return SimpleNamespace(discount_factor=Decimal("0.95"))
            return SimpleNamespace(discount_factor=bad_df)

        monkeypatch.setattr(discounting_module, "discount_factor_for_tenor", fake_bad_df)
        with pytest.raises(ValueError, match="Invalid discount factor"):
            calculate_forward_rate(curve, Decimal("1"), Decimal("2"))

    # Extreme underflow ratio -> ArithmeticError / non-positive ratio caught cleanly
    def fake_extreme_df(_curve: YieldCurve, tenor: Decimal):
        if tenor == Decimal("1"):
            return SimpleNamespace(discount_factor=Decimal("1e-999999999"))
        return SimpleNamespace(discount_factor=Decimal("1e999999999"))

    monkeypatch.setattr(discounting_module, "discount_factor_for_tenor", fake_extreme_df)
    with pytest.raises(ValueError):
        calculate_forward_rate(curve, Decimal("1"), Decimal("2"))


def test_forward_rate_precision_and_deterministic_repeated_calls():
    curve = _make_curve(compounding=CompoundingConvention.SEMIANNUAL)

    results = [
        calculate_forward_rate(curve, Decimal("0.75"), Decimal("1.75"))
        for _ in range(5)
    ]
    assert all(r == results[0] for r in results)

    # Higher Decimal context precision yields even tighter consistency with DF identity
    with localcontext() as ctx:
        ctx.prec = 50
        fwd_hp = calculate_forward_rate(curve, Decimal("0.75"), Decimal("1.75"))
        df1 = discount_factor_for_tenor(curve, Decimal("0.75")).discount_factor
        df2 = discount_factor_for_tenor(curve, Decimal("1.75")).discount_factor
        df_fwd = calculate_discount_factor(
            fwd_hp.forward_rate, Decimal("1"), CompoundingConvention.SEMIANNUAL
        )
        assert abs(df1 * df_fwd - df2) < Decimal("1e-45")


@pytest.mark.parametrize(
    "compounding",
    [
        CompoundingConvention.CONTINUOUS,
        CompoundingConvention.ANNUAL,
        CompoundingConvention.SEMIANNUAL,
    ],
)
def test_krd_and_curve_dv01_across_compounding_and_reconciliation(
    compounding: CompoundingConvention,
):
    bond = _make_bond(
        issue_date=date(2025, 1, 1),
        maturity_date=date(2027, 1, 1),
        settlement_date=date(2025, 1, 1),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
    )
    curve = _make_curve(
        as_of_date=date(2025, 1, 1),
        compounding=compounding,
        extrapolation=ExtrapolationPolicy.FLAT,
        points=[
            YieldCurvePoint(tenor_years=Decimal("0.5"), zero_rate=Decimal("0.06")),
            YieldCurvePoint(tenor_years=Decimal("1"), zero_rate=Decimal("0.07")),
            YieldCurvePoint(tenor_years=Decimal("2"), zero_rate=Decimal("0.08")),
        ],
    )
    original_snapshot = curve.model_dump()

    krd_res = calculate_key_rate_durations(bond, curve)
    dv01_res = calculate_curve_dv01(bond, curve)

    # Original curve is never mutated
    assert curve.model_dump() == original_snapshot

    assert isinstance(krd_res, KeyRateDurationResult)
    assert isinstance(dv01_res, CurveDV01Result)
    assert krd_res.curve_id == curve.curve_id
    assert dv01_res.curve_id == curve.curve_id
    assert krd_res.base_price == dv01_res.base_price == price_bond_from_curve(bond, curve)
    assert len(krd_res.nodes) == 3

    # Verify independent central-difference math directly against price_bond_from_curve()
    bump = Decimal("0.0001")
    for idx, node in enumerate(krd_res.nodes):
        assert isinstance(node, KeyRateDurationNode)
        up_curve = YieldCurve(
            **{
                **curve.model_dump(exclude={"points"}),
                "points": [
                    YieldCurvePoint(
                        tenor_years=p.tenor_years,
                        zero_rate=p.zero_rate + bump if j == idx else p.zero_rate,
                    )
                    for j, p in enumerate(curve.points)
                ],
            }
        )
        down_curve = YieldCurve(
            **{
                **curve.model_dump(exclude={"points"}),
                "points": [
                    YieldCurvePoint(
                        tenor_years=p.tenor_years,
                        zero_rate=p.zero_rate - bump if j == idx else p.zero_rate,
                    )
                    for j, p in enumerate(curve.points)
                ],
            }
        )
        expected_up = price_bond_from_curve(bond, up_curve)
        expected_down = price_bond_from_curve(bond, down_curve)
        assert node.up_price == expected_up
        assert node.down_price == expected_down
        assert node.key_rate_duration == -(expected_up - expected_down) / (
            Decimal("2") * krd_res.base_price * bump
        )
        assert node.key_rate_dv01 == -(expected_up - expected_down) / (
            Decimal("2") * bump
        ) * Decimal("0.0001")
        assert node.key_rate_duration > Decimal("0")
        assert node.key_rate_dv01 > Decimal("0")

    # Under linear zero-rate interpolation + FLAT extrapolation, tent basis functions
    # sum to 1 everywhere; central differences differ only by O(bump_size^2) ~ 1e-8.
    assert abs(krd_res.total_key_rate_duration - dv01_res.parallel_duration) < Decimal("1e-7")
    assert abs(krd_res.total_node_dv01 - dv01_res.curve_dv01) < Decimal("1e-7")


def test_krd_zero_sensitivity_outside_cashflow_support_and_negative_rates():
    # 1Y bond maturing at t=1 (2025-01-01 to 2026-01-01, 365 days)
    bond = _make_bond(
        issue_date=date(2025, 1, 1),
        maturity_date=date(2026, 1, 1),
        settlement_date=date(2025, 1, 1),
        coupon_frequency=CouponFrequency.ANNUAL,
    )
    # Curve includes 0.5Y, 1Y, 2Y, and 5Y nodes; 5Y is outside cash-flow support [0.5, 2]
    # and uses negative zero rates under CONTINUOUS compounding.
    curve = _make_curve(
        as_of_date=date(2025, 1, 1),
        compounding=CompoundingConvention.CONTINUOUS,
        extrapolation=ExtrapolationPolicy.REJECT,
        points=[
            YieldCurvePoint(tenor_years=Decimal("0.5"), zero_rate=Decimal("-0.03")),
            YieldCurvePoint(tenor_years=Decimal("1"), zero_rate=Decimal("-0.02")),
            YieldCurvePoint(tenor_years=Decimal("2"), zero_rate=Decimal("-0.01")),
            YieldCurvePoint(tenor_years=Decimal("5"), zero_rate=Decimal("0.01")),
        ],
    )

    krd_res = calculate_key_rate_durations(bond, curve)
    dv01_res = calculate_curve_dv01(bond, curve)

    # Only t=1Y node affects cash flow at t=1; 0.5Y, 2Y, and 5Y have zero sensitivity
    assert krd_res.nodes[0].key_rate_duration == Decimal("0")
    assert krd_res.nodes[1].key_rate_duration > Decimal("0")
    assert krd_res.nodes[2].key_rate_duration == Decimal("0")
    assert krd_res.nodes[3].key_rate_duration == Decimal("0")
    assert krd_res.nodes[3].up_price == krd_res.base_price
    assert krd_res.nodes[3].down_price == krd_res.base_price
    assert dv01_res.curve_dv01 > Decimal("0")

    # Negative rates also work under ANNUAL (> -1) and SEMIANNUAL (> -2)
    semi_neg_curve = _make_curve(
        as_of_date=date(2025, 1, 1),
        compounding=CompoundingConvention.SEMIANNUAL,
        extrapolation=ExtrapolationPolicy.FLAT,
        points=[
            YieldCurvePoint(tenor_years=Decimal("1"), zero_rate=Decimal("-0.50")),
            YieldCurvePoint(tenor_years=Decimal("2"), zero_rate=Decimal("-0.40")),
        ],
    )
    semi_krd = calculate_key_rate_durations(bond, semi_neg_curve)
    semi_dv01 = calculate_curve_dv01(bond, semi_neg_curve)
    assert semi_krd.total_key_rate_duration > Decimal("0")
    assert semi_dv01.curve_dv01 > Decimal("0")


def test_flat_curve_dv01_matches_ytm_analytics_when_conventions_align():
    # Aligned case: non-leap ANNUAL ACT/365F bond (t=1, t=2) on flat ANNUAL ACT/365F curve
    annual_bond = _make_bond(
        issue_date=date(2025, 1, 1),
        maturity_date=date(2027, 1, 1),
        settlement_date=date(2025, 1, 1),
        coupon_frequency=CouponFrequency.ANNUAL,
        day_count=DayCountConvention.ACT_365_FIXED,
    )
    flat_curve = _make_curve(
        as_of_date=date(2025, 1, 1),
        day_count=DayCountConvention.ACT_365_FIXED,
        compounding=CompoundingConvention.ANNUAL,
        extrapolation=ExtrapolationPolicy.FLAT,
        points=[YieldCurvePoint(tenor_years=Decimal("1"), zero_rate=Decimal("0.08"))],
    )

    curve_dv01_res = calculate_curve_dv01(annual_bond, flat_curve, bump_size=Decimal("0.0001"))
    ytm_mod_dur = calculate_ytm_modified_duration(annual_bond, Decimal("0.08"))
    ytm_dv01 = calculate_ytm_dv01(annual_bond, Decimal("0.08"))

    # Central finite difference at bump=1e-4 agrees with analytic derivative to O(bump^2) ~ 1e-7
    assert abs(curve_dv01_res.parallel_duration - ytm_mod_dur) < Decimal("1e-6")
    assert abs(curve_dv01_res.curve_dv01 - ytm_dv01) < Decimal("1e-6")


def test_krd_and_dv01_minimum_bump_size_and_bump_normalization():
    bond = _make_bond(
        issue_date=date(2025, 1, 1),
        maturity_date=date(2027, 1, 1),
        settlement_date=date(2025, 1, 1),
    )
    curve = _make_curve(
        as_of_date=date(2025, 1, 1),
        extrapolation=ExtrapolationPolicy.FLAT,
    )

    res_default = calculate_curve_dv01(bond, curve, bump_size=Decimal("0.0001"))
    res_min = calculate_curve_dv01(bond, curve, bump_size=MIN_BUMP_SIZE)
    krd_min = calculate_key_rate_durations(bond, curve, bump_size=MIN_BUMP_SIZE)

    # DV01 remains normalized to 1 bp regardless of bump_size (agrees within O(1e-4^2))
    assert abs(res_default.curve_dv01 - res_min.curve_dv01) < Decimal("1e-6")
    assert abs(krd_min.total_node_dv01 - res_min.curve_dv01) < Decimal("1e-14")


def test_krd_and_dv01_validation_and_domain_errors():
    bond = _make_bond(
        issue_date=date(2025, 1, 1),
        maturity_date=date(2027, 1, 1),
        settlement_date=date(2025, 1, 1),
    )
    curve = _make_curve(
        as_of_date=date(2025, 1, 1),
        extrapolation=ExtrapolationPolicy.FLAT,
    )

    # Wrong bond/curve types
    with pytest.raises(TypeError):
        calculate_key_rate_durations("not-bond", curve)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        calculate_curve_dv01(bond, "not-curve")  # type: ignore[arg-type]

    # Invalid bump sizes: float, bool, zero, negative, below MIN_BUMP_SIZE, NaN, +-Inf
    for bad_type in (0.0001, True, "0.0001"):
        with pytest.raises(TypeError):
            calculate_key_rate_durations(bond, curve, bump_size=bad_type)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            calculate_curve_dv01(bond, curve, bump_size=bad_type)  # type: ignore[arg-type]

    for bad_val in (
        Decimal("0"),
        Decimal("-0.0001"),
        MIN_BUMP_SIZE / Decimal("10"),
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ):
        with pytest.raises(ValueError):
            calculate_key_rate_durations(bond, curve, bump_size=bad_val)
        with pytest.raises(ValueError):
            calculate_curve_dv01(bond, curve, bump_size=bad_val)

    # ANNUAL bumped-rate domain violation (1 + (z - bump) <= 0)
    near_limit_annual = _make_curve(
        as_of_date=date(2025, 1, 1),
        compounding=CompoundingConvention.ANNUAL,
        extrapolation=ExtrapolationPolicy.FLAT,
        points=[YieldCurvePoint(tenor_years=Decimal("1"), zero_rate=Decimal("-0.99995"))],
    )
    with pytest.raises(ValueError, match="downward"):
        calculate_key_rate_durations(bond, near_limit_annual, bump_size=Decimal("0.0001"))
    with pytest.raises(ValueError, match="parallel downward shift"):
        calculate_curve_dv01(bond, near_limit_annual, bump_size=Decimal("0.0001"))

    # SEMIANNUAL bumped-rate domain violation (1 + (z - bump)/2 <= 0)
    near_limit_semi = _make_curve(
        as_of_date=date(2025, 1, 1),
        compounding=CompoundingConvention.SEMIANNUAL,
        extrapolation=ExtrapolationPolicy.FLAT,
        points=[YieldCurvePoint(tenor_years=Decimal("1"), zero_rate=Decimal("-1.99995"))],
    )
    with pytest.raises(ValueError, match="downward"):
        calculate_key_rate_durations(bond, near_limit_semi, bump_size=Decimal("0.0001"))
    with pytest.raises(ValueError, match="parallel downward shift"):
        calculate_curve_dv01(bond, near_limit_semi, bump_size=Decimal("0.0001"))

    # Currency mismatch, valuation-date mismatch, and REJECT extrapolation failures
    with pytest.raises(ValueError, match="Currency mismatch"):
        calculate_key_rate_durations(bond, _make_curve(currency="USD", extrapolation=ExtrapolationPolicy.FLAT))
    with pytest.raises(ValueError, match="Valuation date mismatch"):
        calculate_curve_dv01(bond, _make_curve(as_of_date=date(2025, 1, 2), extrapolation=ExtrapolationPolicy.FLAT))
    with pytest.raises(ValueError, match="below minimum"):
        calculate_key_rate_durations(
            bond,
            _make_curve(
                as_of_date=date(2025, 1, 1),
                extrapolation=ExtrapolationPolicy.REJECT,
                points=[YieldCurvePoint(tenor_years=Decimal("1"), zero_rate=Decimal("0.07"))],
            ),
        )


def test_krd_and_dv01_deterministic_repeated_calls():
    bond = _make_bond(
        issue_date=date(2025, 1, 1),
        maturity_date=date(2027, 1, 1),
        settlement_date=date(2025, 1, 1),
    )
    curve = _make_curve(
        as_of_date=date(2025, 1, 1),
        extrapolation=ExtrapolationPolicy.FLAT,
    )

    krd_runs = [calculate_key_rate_durations(bond, curve) for _ in range(3)]
    dv01_runs = [calculate_curve_dv01(bond, curve) for _ in range(3)]

    assert all(r == krd_runs[0] for r in krd_runs)
    assert all(r == dv01_runs[0] for r in dv01_runs)
