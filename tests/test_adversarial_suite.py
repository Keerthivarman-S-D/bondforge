import random
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import pytest
from pydantic import ValidationError

from bondforge.cashflows.generator import generate_cashflows
from bondforge.conventions.calendars import (
    BusinessDayConvention,
    HolidayCalendar,
    adjust_business_day,
)
from bondforge.conventions.day_count import year_fraction
from bondforge.elasticity import (
    ConstantElasticityDemandModel,
    DemandObservation,
    estimate_price_elasticity,
    predict_quantity,
)
from bondforge.market_data.processor import ingest_market_data
from bondforge.models.bond import (
    Bond,
    CouponFrequency,
    DayCountConvention,
    StubConvention,
)
from bondforge.models.market_data import (
    DuplicateResolutionPolicy,
    MarketDataSource,
    MarketQuote,
    PriceQuote,
    PriceType,
    QuoteValidationStatus,
)
from bondforge.models.yield_curve import (
    CompoundingConvention,
    ExtrapolationPolicy,
    YieldCurve,
    YieldCurvePoint,
)
from bondforge.pricing.accrued_interest import calculate_accrued_interest
from bondforge.pricing.analytics import (
    calculate_risk_metrics,
    calculate_ytm,
)
from bondforge.pricing.bond_pricer import FREQUENCY_MAP, price_bond
from bondforge.pricing.discounting import (
    calculate_discount_factor,
    calculate_forward_rate,
    discount_factor_for_tenor,
    interpolate_zero_rate,
)
from bondforge.pricing.price_conventions import (
    calculate_clean_price,
    calculate_dirty_price,
)
from bondforge.schedule.generator import generate_schedule, shift_months


_PORTFOLIO_SEED = 20260412
_FREQUENCIES = (
    CouponFrequency.ANNUAL,
    CouponFrequency.SEMIANNUAL,
    CouponFrequency.QUARTERLY,
    CouponFrequency.MONTHLY,
)
_DAY_COUNTS = (
    DayCountConvention.ACT_365_FIXED,
    DayCountConvention.ACT_360,
)
_PERIOD_MONTHS = {
    CouponFrequency.ANNUAL: 12,
    CouponFrequency.SEMIANNUAL: 6,
    CouponFrequency.QUARTERLY: 3,
    CouponFrequency.MONTHLY: 1,
}


def _generate_heterogeneous_bond(rng: random.Random, index: int) -> Bond:
    frequency = _FREQUENCIES[index % len(_FREQUENCIES)]
    day_count = _DAY_COUNTS[(index // len(_FREQUENCIES)) % len(_DAY_COUNTS)]
    interval_months = _PERIOD_MONTHS[frequency]

    issue_year = rng.randint(2020, 2025)
    issue_month = rng.randint(1, 12)
    end_of_month = (index % 5) == 0
    if end_of_month:
        issue_date = shift_months(date(issue_year, issue_month, 1), 1) - timedelta(days=1)
    else:
        issue_day = rng.randint(1, 28)
        issue_date = date(issue_year, issue_month, issue_day)

    # Mix regular aligned bonds and explicit stub bonds (with >= 2 periods for long stubs)
    use_stub = (index % 3) != 0
    if not use_stub:
        num_periods = rng.randint(2, max(3, min(360, 240 // interval_months)))
        maturity_date = shift_months(
            issue_date,
            num_periods * interval_months,
            end_of_month=end_of_month,
        )
        stub_convention = StubConvention.NONE
    else:
        stub_choices = (
            StubConvention.SHORT_FIRST,
            StubConvention.LONG_FIRST,
            StubConvention.SHORT_FINAL,
            StubConvention.LONG_FINAL,
        )
        stub_convention = stub_choices[index % len(stub_choices)]
        min_periods = 3 if stub_convention in (StubConvention.LONG_FIRST, StubConvention.LONG_FINAL) else 2
        base_periods = rng.randint(min_periods, max(min_periods + 1, 120 // interval_months))
        extra_days = rng.randint(5, 25)
        maturity_date = shift_months(
            issue_date,
            base_periods * interval_months,
            end_of_month=end_of_month,
        ) + timedelta(days=extra_days)

    span_days = (maturity_date - issue_date).days
    # Keep settlement strictly before maturity and safe from 3-day weekend rollbacks
    max_settle_offset = max(0, span_days - 10)
    settle_offset = rng.randint(0, max_settle_offset) if max_settle_offset > 0 else 0
    settlement_date = issue_date + timedelta(days=settle_offset)

    # Ensure settlement does not land on an exact unadjusted/adjusted weekend boundary edge
    bdc = (
        BusinessDayConvention.FOLLOWING
        if (index % 2) == 0
        else BusinessDayConvention.UNADJUSTED
    )

    coupon_choices = (
        Decimal("0"),
        Decimal("0.0001"),
        Decimal("0.0425"),
        Decimal("0.075"),
        Decimal("0.12"),
        Decimal("0.5"),
        Decimal("1"),
    )
    coupon_rate = coupon_choices[rng.randrange(len(coupon_choices))]
    face_value = Decimal(rng.choice(["100", "1000", "10000", "250000", "1000000"]))

    return Bond(
        bond_id=f"GEN-BOND-{index:04d}",
        issuer=f"Generated Issuer {index % 17}",
        face_value=face_value,
        coupon_rate=coupon_rate,
        issue_date=issue_date,
        maturity_date=maturity_date,
        settlement_date=settlement_date,
        coupon_frequency=frequency,
        day_count=day_count,
        currency=rng.choice(["INR", "USD", "EUR"]),
        end_of_month=end_of_month,
        stub_convention=stub_convention,
        business_day_convention=bdc,
    )


def test_large_heterogeneous_portfolio_1020_instruments_invariants():
    rng = random.Random(_PORTFOLIO_SEED)
    portfolio_size = 1020
    yield_grid = (
        Decimal("-0.35"),
        Decimal("-0.05"),
        Decimal("0"),
        Decimal("0.045"),
        Decimal("0.12"),
        Decimal("0.35"),
    )

    invariant_checks = 0
    for idx in range(portfolio_size):
        bond = _generate_heterogeneous_bond(rng, idx)
        yield_idx = idx % (len(yield_grid) - 1)
        y_low = yield_grid[yield_idx]
        y_high = yield_grid[yield_idx + 1]

        cashflows = generate_cashflows(bond)
        assert len(cashflows) >= 1
        invariant_checks += 1

        for pos, cf in enumerate(cashflows):
            assert cf.total_amount == cf.interest_amount + cf.principal_amount
            assert cf.total_amount >= Decimal("0")
            if pos > 0:
                assert cashflows[pos - 1].payment_date <= cf.payment_date
            if pos < len(cashflows) - 1:
                assert cf.principal_amount == Decimal("0")
            else:
                assert cf.principal_amount == bond.face_value
            invariant_checks += 1

        accrued = calculate_accrued_interest(bond)
        assert accrued.is_finite() and accrued >= Decimal("0")
        invariant_checks += 1

        p_low = price_bond(bond, y_low)
        p_high = price_bond(bond, y_high)
        assert isinstance(p_low, Decimal) and p_low.is_finite() and p_low > Decimal("0")
        assert isinstance(p_high, Decimal) and p_high.is_finite() and p_high > Decimal("0")
        assert p_low > p_high
        invariant_checks += 3

        clean = calculate_clean_price(p_low, accrued)
        reconstructed_dirty = calculate_dirty_price(clean, accrued)
        ulp_tol = max(Decimal("1e-24"), p_low * Decimal("1e-25"))
        assert abs(reconstructed_dirty - p_low) <= ulp_tol
        invariant_checks += 1

    assert invariant_checks > 5000


def test_generated_ytm_and_risk_metrics_finite_difference_invariants():
    rng = random.Random(_PORTFOLIO_SEED + 1)
    sample_count = 48
    test_yields = (
        Decimal("-0.20"),
        Decimal("0"),
        Decimal("0.0725"),
        Decimal("0.65"),
    )

    for idx in range(sample_count):
        bond = _generate_heterogeneous_bond(rng, idx)
        # Keep maturities moderate for tight finite-difference step checks
        if (bond.maturity_date - bond.settlement_date).days > 3650:
            bond = bond.model_copy(
                update={
                    "maturity_date": shift_months(
                        bond.issue_date,
                        4 * _PERIOD_MONTHS[bond.coupon_frequency],
                        end_of_month=bond.end_of_month,
                    ),
                    "stub_convention": StubConvention.NONE,
                }
            )
            if bond.settlement_date >= bond.maturity_date:
                bond = bond.model_copy(update={"settlement_date": bond.issue_date})

        annual_yield = test_yields[idx % len(test_yields)]
        dirty = price_bond(bond, annual_yield)
        ytm_tol = Decimal("1e-8")
        solved_ytm = calculate_ytm(bond, dirty, tolerance=ytm_tol)
        assert abs(price_bond(bond, solved_ytm) - dirty) <= ytm_tol
        assert abs(solved_ytm - annual_yield) < Decimal("1e-9")

        metrics = calculate_risk_metrics(bond, annual_yield)
        payments_per_year = Decimal(FREQUENCY_MAP[bond.coupon_frequency])
        discount_base = Decimal("1") + annual_yield / payments_per_year
        assert metrics.dirty_price == dirty
        assert metrics.macaulay_duration > Decimal("0")
        assert metrics.modified_duration == metrics.macaulay_duration / discount_base
        assert metrics.convexity > Decimal("0")
        assert metrics.dv01 == metrics.modified_duration * dirty * Decimal("0.0001")

        dy = Decimal("1e-6")
        p_up = price_bond(bond, annual_yield + dy)
        p_dn = price_bond(bond, annual_yield - dy)
        fd_mod_dur = -(p_up - p_dn) / (Decimal("2") * dy * dirty)
        fd_dv01 = -(p_up - p_dn) / (Decimal("2") * dy) * Decimal("0.0001")
        assert abs(metrics.modified_duration - fd_mod_dur) < Decimal("1e-7")
        assert abs(metrics.dv01 - fd_dv01) < Decimal("1e-4")

        dy2 = Decimal("1e-5")
        p_up2 = price_bond(bond, annual_yield + dy2)
        p_dn2 = price_bond(bond, annual_yield - dy2)
        fd_conv = (p_up2 - Decimal("2") * dirty + p_dn2) / ((dy2 ** 2) * dirty)
        assert abs(metrics.convexity - fd_conv) < Decimal("1e-4")


def test_extreme_yields_maturities_and_domain_limits():
    # 1-day leap-day maturity zero-coupon bond
    one_day_zc = Bond(
        bond_id="SHORT-1D-ZC",
        issuer="Edge Issuer",
        face_value=Decimal("10000"),
        coupon_rate=Decimal("0"),
        issue_date=date(2024, 2, 28),
        maturity_date=date(2024, 2, 29),
        settlement_date=date(2024, 2, 28),
        coupon_frequency=CouponFrequency.ANNUAL,
        day_count=DayCountConvention.ACT_365_FIXED,
        stub_convention=StubConvention.SHORT_FIRST,
    )
    assert price_bond(one_day_zc, Decimal("0")) == Decimal("10000")
    p_hi = price_bond(one_day_zc, Decimal("50"))
    assert Decimal("0") < p_hi < Decimal("10000")
    assert abs(calculate_ytm(one_day_zc, p_hi) - Decimal("50")) < Decimal("1e-8")

    # 40-year leap-day EOM bond with 100% coupon
    long_eom = Bond(
        bond_id="LONG-40Y-100PCT",
        issuer="Edge Issuer",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("1"),
        issue_date=date(2024, 2, 29),
        maturity_date=date(2064, 2, 29),
        settlement_date=date(2024, 2, 29),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_360,
        end_of_month=True,
    )
    assert price_bond(long_eom, Decimal("0.15")) > Decimal("1000")
    assert price_bond(long_eom, Decimal("25")) > Decimal("0")

    # Sub-annual extreme valid negative yields vs out-of-domain rejection
    domain_cases = (
        (CouponFrequency.ANNUAL, Decimal("-0.9999"), Decimal("-1")),
        (CouponFrequency.SEMIANNUAL, Decimal("-1.999"), Decimal("-2")),
        (CouponFrequency.QUARTERLY, Decimal("-3.99"), Decimal("-4")),
        (CouponFrequency.MONTHLY, Decimal("-11.99"), Decimal("-12")),
    )
    for freq, valid_neg, invalid_neg in domain_cases:
        bond = Bond(
            bond_id=f"NEG-{freq.value}",
            issuer="Edge Issuer",
            face_value=Decimal("10000"),
            coupon_rate=Decimal("0.05"),
            issue_date=date(2024, 1, 1),
            maturity_date=date(2025, 1, 1),
            settlement_date=date(2024, 7, 1),
            coupon_frequency=freq,
            day_count=DayCountConvention.ACT_365_FIXED,
        )
        assert price_bond(bond, valid_neg) > Decimal("0")
        with pytest.raises(ValueError, match="greater than zero"):
            price_bond(bond, invalid_neg)


def test_schedule_adversarial_leap_holidays_and_rollback_consistency():
    # Holiday calendar rejecting all 7 weekdays is rejected
    with pytest.raises(ValidationError):
        HolidayCalendar(weekend_days=frozenset(range(7)))

    # Multi-day holiday cascade across month end: 2024-11-30 (Sat), 2024-12-01 (Sun), 2024-12-02 (Holiday)
    cal = HolidayCalendar(holidays=frozenset({date(2024, 12, 2), date(2024, 11, 29)}))
    # FOLLOWING pushes 2024-11-30 -> 2024-12-03
    assert adjust_business_day(date(2024, 11, 30), BusinessDayConvention.FOLLOWING, cal) == date(2024, 12, 3)
    # MODIFIED_FOLLOWING crosses month boundary so rolls back past 2024-11-29 holiday -> 2024-11-28
    assert adjust_business_day(
        date(2024, 11, 30), BusinessDayConvention.MODIFIED_FOLLOWING, cal
    ) == date(2024, 11, 28)

    # Consistent ValueError across all pricing functions in rollback [payment_date, accrual_end)
    # 2024-11-30 is Saturday; FOLLOWING crosses into Dec, so MODIFIED_FOLLOWING rolls back to Nov 28
    rollback_bond = Bond(
        bond_id="ROLLBACK-CONSISTENCY",
        issuer="Edge Issuer",
        face_value=Decimal("10000"),
        coupon_rate=Decimal("0.08"),
        issue_date=date(2024, 5, 30),
        maturity_date=date(2025, 5, 30),
        settlement_date=date(2024, 11, 29),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_365_FIXED,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        holiday_calendar=cal,
    )
    periods = generate_schedule(rollback_bond)
    assert periods[0].payment_date == date(2024, 11, 28)
    assert periods[0].accrual_end == date(2024, 11, 30)

    for fn in (
        lambda: generate_cashflows(rollback_bond),
        lambda: calculate_accrued_interest(rollback_bond),
        lambda: price_bond(rollback_bond, Decimal("0.08")),
        lambda: calculate_ytm(rollback_bond, Decimal("10000")),
        lambda: calculate_risk_metrics(rollback_bond, Decimal("0.08")),
    ):
        with pytest.raises(ValueError, match="Unsupported settlement date"):
            fn()

    # Leap-year day count verification (2024-02-28 -> 2025-02-28 has 366 days because of 2024-02-29)
    assert year_fraction(date(2024, 2, 28), date(2025, 2, 28), DayCountConvention.ACT_365_FIXED) == (
        Decimal("366") / Decimal("365")
    )
    assert year_fraction(date(2025, 2, 28), date(2026, 2, 28), DayCountConvention.ACT_365_FIXED) == Decimal("1")


def test_yield_curve_adversarial_extrapolation_boundaries_and_forward_grid():
    rng = random.Random(_PORTFOLIO_SEED + 2)
    points = [
        YieldCurvePoint(tenor_years=Decimal("0.25"), zero_rate=Decimal("0.055")),
        YieldCurvePoint(tenor_years=Decimal("1"), zero_rate=Decimal("0.062")),
        YieldCurvePoint(tenor_years=Decimal("2.5"), zero_rate=Decimal("0.069")),
        YieldCurvePoint(tenor_years=Decimal("5"), zero_rate=Decimal("0.074")),
        YieldCurvePoint(tenor_years=Decimal("10"), zero_rate=Decimal("0.078")),
    ]

    for conv in CompoundingConvention:
        flat_curve = YieldCurve(
            curve_id=f"GRID-{conv.value}",
            currency="USD",
            as_of_date=date(2025, 1, 15),
            compounding=conv,
            extrapolation=ExtrapolationPolicy.FLAT,
            points=points,
        )
        reject_curve = flat_curve.model_copy(update={"extrapolation": ExtrapolationPolicy.REJECT})

        # Boundary lookup and extrapolation
        assert interpolate_zero_rate(reject_curve, Decimal("0.25")) == Decimal("0.055")
        assert interpolate_zero_rate(reject_curve, Decimal("10")) == Decimal("0.078")
        assert interpolate_zero_rate(flat_curve, Decimal("0.05")) == Decimal("0.055")
        assert interpolate_zero_rate(flat_curve, Decimal("25")) == Decimal("0.078")
        with pytest.raises(ValueError, match="below minimum"):
            interpolate_zero_rate(reject_curve, Decimal("0.2499"))
        with pytest.raises(ValueError, match="exceeds maximum"):
            interpolate_zero_rate(reject_curve, Decimal("10.0001"))

        # Forward-rate identity DF(t1) * DF_fwd(t1, t2) == DF(t2) on generated pairs
        for _ in range(15):
            t1 = Decimal(str(round(rng.uniform(0.0, 12.0), 4)))
            t2 = t1 + Decimal(str(round(rng.uniform(0.05, 8.0), 4)))
            df1 = discount_factor_for_tenor(flat_curve, t1).discount_factor
            df2 = discount_factor_for_tenor(flat_curve, t2).discount_factor
            fwd = calculate_forward_rate(flat_curve, t1, t2)
            df_fwd = calculate_discount_factor(fwd.forward_rate, t2 - t1, conv)
            assert df1 > Decimal("0") and df2 > Decimal("0") and df_fwd > Decimal("0")
            assert abs(df1 * df_fwd - df2) < Decimal("1e-23")


def test_market_data_adversarial_permutation_invariance_and_missing_fields():
    rng = random.Random(_PORTFOLIO_SEED + 3)
    as_of = datetime(2025, 3, 1, 12, 0, tzinfo=timezone.utc)
    bond = Bond(
        bond_id="MKT-ADV-001",
        issuer="Market Issuer",
        face_value=Decimal("10000"),
        coupon_rate=Decimal("0.08"),
        issue_date=date(2024, 3, 1),
        maturity_date=date(2026, 3, 1),
        settlement_date=date(2025, 3, 1),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_365_FIXED,
        currency="USD",
    )

    tz_plus_530 = timezone(timedelta(hours=5, minutes=30))
    tz_minus_500 = timezone(timedelta(hours=-5))
    records = [
        MarketQuote(
            instrument_id="MKT-ADV-001",
            source=MarketDataSource(source_id="SRC_B", source_name="Source B", priority=2),
            timestamp=datetime(2025, 3, 1, 17, 0, tzinfo=tz_plus_530),  # 11:30 UTC
            currency="USD",
            price_quote=PriceQuote(price=Decimal("9950"), price_type=PriceType.CLEAN),
        ),
        MarketQuote(
            instrument_id="MKT-ADV-001",
            source=MarketDataSource(source_id="SRC_A", source_name="Source A", priority=1),
            timestamp=datetime(2025, 3, 1, 6, 30, tzinfo=tz_minus_500),  # 11:30 UTC (identical instant)
            currency="USD",
            price_quote=PriceQuote(price=Decimal("9960"), price_type=PriceType.CLEAN),
        ),
        {
            "instrument_id": "MKT-ADV-001",
            "source": {"source_id": "SRC_STALE", "source_name": "Stale", "priority": 1},
            "timestamp": "2025-03-01T09:00:00+00:00",
            "currency": "USD",
            "price_quote": {"price": "9900"},
        },
        {
            "instrument_id": "MKT-ADV-001",
            "timestamp": "2025-03-01T11:55:00+00:00",
            # Missing source and payload
        },
    ]

    for policy in (
        DuplicateResolutionPolicy.LATEST_TIMESTAMP,
        DuplicateResolutionPolicy.HIGHEST_PRIORITY_SOURCE,
    ):
        baseline = ingest_market_data(
            records,
            as_of=as_of,
            max_age=timedelta(hours=1),
            bonds={bond.bond_id: bond},
            duplicate_policy=policy,
            strict=False,
        )
        assert baseline.get_quote("MKT-ADV-001").quote.source.source_id == "SRC_A"
        assert len(baseline.raw_errors) == 1
        assert [item.status for item in baseline.flagged].count(QuoteValidationStatus.STALE) == 1
        assert [item.status for item in baseline.flagged].count(QuoteValidationStatus.DUPLICATE) == 1

        for _ in range(5):
            shuffled = list(records)
            rng.shuffle(shuffled)
            snap = ingest_market_data(
                shuffled,
                as_of=as_of,
                max_age=timedelta(hours=1),
                bonds={bond.bond_id: bond},
                duplicate_policy=policy,
                strict=False,
            )
            assert snap.accepted == baseline.accepted
            assert snap.flagged == baseline.flagged


def test_elasticity_adversarial_underflow_overflow_and_precision_limits():
    # Extreme positive elasticity causing Decimal overflow at P > P_ref
    overflow_model = ConstantElasticityDemandModel(
        reference_price=Decimal("100"),
        reference_quantity=Decimal("100"),
        price_elasticity=Decimal("10000000"),
    )
    with pytest.raises(ValueError, match="Decimal arithmetic error"):
        predict_quantity(overflow_model, Decimal("1000"))

    # Extreme negative elasticity causing Decimal subnormal underflow to 0
    underflow_model = ConstantElasticityDemandModel(
        reference_price=Decimal("100"),
        reference_quantity=Decimal("100"),
        price_elasticity=Decimal("-1000050"),
    )
    with pytest.raises(ValueError, match="strictly positive"):
        predict_quantity(underflow_model, Decimal("1000"))

    # Near-equal prices whose ratio rounds to 1 at 28-digit Decimal precision -> ln(P2/P1) == 0
    obs_a = DemandObservation(price=Decimal("100000000000000000000000000000"), quantity=Decimal("100"))
    obs_b = DemandObservation(price=Decimal("100000000000000000000000000001"), quantity=Decimal("99"))
    with pytest.raises(ValueError, match="logarithm is zero"):
        estimate_price_elasticity(obs_a, obs_b)

    # Generated valid grid remains finite and strictly positive
    rng = random.Random(_PORTFOLIO_SEED + 4)
    for _ in range(30):
        e = Decimal(str(round(rng.uniform(-4.0, 2.0), 4)))
        model = ConstantElasticityDemandModel(
            reference_price=Decimal("10000"),
            reference_quantity=Decimal("500"),
            price_elasticity=e,
        )
        p = Decimal(str(round(rng.uniform(2000.0, 20000.0), 2)))
        q = predict_quantity(model, p)
        assert isinstance(q, Decimal) and q.is_finite() and q > Decimal("0")
