from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import pytest

from bondforge.market_data.processor import validate_quote
from bondforge.models.bond import Bond, CouponFrequency, DayCountConvention
from bondforge.models.market_data import (
    MarketDataSource,
    MarketQuote,
    PriceQuote,
    PriceType,
    QuoteValidationStatus,
    ValidatedQuote,
    YieldQuote,
)
import bondforge.pricing.market_pricing as market_pricing_module
from bondforge.pricing.accrued_interest import calculate_accrued_interest
from bondforge.pricing.bond_pricer import price_bond
from bondforge.pricing.market_pricing import (
    MarketQuoteEvaluation,
    evaluate_quote_for_bond,
    normalize_quote_prices,
)
from bondforge.pricing.price_conventions import (
    calculate_clean_price,
    calculate_dirty_price,
)


def _make_bond(**overrides) -> Bond:
    params = dict(
        bond_id="MKT-BOND-001",
        issuer="ABC Corporation",
        face_value=Decimal("10000"),
        coupon_rate=Decimal("0.08"),
        issue_date=date(2024, 1, 1),
        maturity_date=date(2026, 1, 1),
        settlement_date=date(2024, 8, 15),
        coupon_frequency=CouponFrequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_365_FIXED,
        currency="INR",
    )
    params.update(overrides)
    return Bond(**params)


def _make_source(source_id: str = "SAMPLE_FEED") -> MarketDataSource:
    return MarketDataSource(
        source_id=source_id,
        source_name="Sample Market Feed",
        priority=1,
    )


def _make_validated_quote(
    bond: Bond,
    *,
    price_quote: PriceQuote | None = None,
    yield_quote: YieldQuote | None = None,
    currency: str | None = None,
    instrument_id: str | None = None,
    status: QuoteValidationStatus = QuoteValidationStatus.VALID,
) -> ValidatedQuote:
    as_of = datetime(2024, 8, 15, 12, 0, tzinfo=timezone.utc)
    quote = MarketQuote(
        instrument_id=instrument_id or bond.bond_id,
        source=_make_source(),
        timestamp=datetime(2024, 8, 15, 11, 45, tzinfo=timezone.utc),
        currency=currency or bond.currency,
        price_quote=price_quote,
        yield_quote=yield_quote,
    )
    if status == QuoteValidationStatus.VALID:
        return validate_quote(quote, as_of=as_of)
    return ValidatedQuote(
        quote=quote,
        status=status,
        age_seconds=Decimal("900"),
        reasons=[f"Flagged as {status.value}"],
    )


def test_normalize_clean_and_dirty_quote_prices():
    bond = _make_bond()
    accrued = calculate_accrued_interest(bond)
    assert accrued > Decimal("0")

    # Clean price quote
    clean_input = Decimal("9850.25")
    clean_q = PriceQuote(price=clean_input, price_type=PriceType.CLEAN)
    norm_clean, norm_dirty, norm_accrued = normalize_quote_prices(bond, clean_q)
    assert norm_accrued == accrued
    assert norm_clean == clean_input
    assert norm_dirty == calculate_dirty_price(clean_input, accrued)

    # Dirty price quote
    dirty_input = Decimal("9948.88")
    dirty_q = PriceQuote(price=dirty_input, price_type=PriceType.DIRTY)
    norm_clean2, norm_dirty2, norm_accrued2 = normalize_quote_prices(bond, dirty_q)
    assert norm_accrued2 == accrued
    assert norm_dirty2 == dirty_input
    assert norm_clean2 == calculate_clean_price(dirty_input, accrued)


def test_evaluate_clean_price_only_quote():
    bond = _make_bond()
    true_yield = Decimal("0.095")
    expected_dirty = price_bond(bond, true_yield)
    accrued = calculate_accrued_interest(bond)
    clean_price = calculate_clean_price(expected_dirty, accrued)

    vq = _make_validated_quote(
        bond,
        price_quote=PriceQuote(price=clean_price, price_type=PriceType.CLEAN),
    )
    result = evaluate_quote_for_bond(bond, vq)

    assert isinstance(result, MarketQuoteEvaluation)
    assert result.observed_clean_price == clean_price
    assert result.observed_dirty_price == expected_dirty
    assert result.accrued_interest == accrued
    assert result.implied_ytm is not None
    assert abs(result.implied_ytm - true_yield) < Decimal("1e-10")

    # Model prices, supplied yield, differences, and consistency must be None
    assert result.supplied_yield is None
    assert result.model_clean_price is None
    assert result.model_dirty_price is None
    assert result.yield_difference is None
    assert result.price_difference is None
    assert result.is_yield_consistent is None


def test_evaluate_dirty_price_only_quote():
    bond = _make_bond()
    true_yield = Decimal("0.0725")
    dirty_price = price_bond(bond, true_yield)
    accrued = calculate_accrued_interest(bond)

    vq = _make_validated_quote(
        bond,
        price_quote=PriceQuote(price=dirty_price, price_type=PriceType.DIRTY),
    )
    result = evaluate_quote_for_bond(bond, vq)

    assert result.observed_dirty_price == dirty_price
    assert result.observed_clean_price == calculate_clean_price(dirty_price, accrued)
    assert result.implied_ytm is not None
    assert abs(result.implied_ytm - true_yield) < Decimal("1e-10")
    assert result.supplied_yield is None
    assert result.model_dirty_price is None
    assert result.model_clean_price is None
    assert result.is_yield_consistent is None


def test_evaluate_yield_only_quote():
    bond = _make_bond()
    supplied_yield = Decimal("0.085")
    expected_dirty = price_bond(bond, supplied_yield)
    accrued = calculate_accrued_interest(bond)
    expected_clean = calculate_clean_price(expected_dirty, accrued)

    vq = _make_validated_quote(
        bond,
        yield_quote=YieldQuote(annual_yield=supplied_yield),
    )
    result = evaluate_quote_for_bond(bond, vq)

    assert result.supplied_yield == supplied_yield
    assert result.model_dirty_price == expected_dirty
    assert result.model_clean_price == expected_clean
    assert result.accrued_interest == accrued

    # Observed prices, implied_ytm, differences, and consistency must be None
    assert result.observed_clean_price is None
    assert result.observed_dirty_price is None
    assert result.implied_ytm is None
    assert result.yield_difference is None
    assert result.price_difference is None
    assert result.is_yield_consistent is None


def test_evaluate_price_and_yield_consistent_quote():
    bond = _make_bond()
    true_yield = Decimal("0.09")
    dirty_price = price_bond(bond, true_yield)
    accrued = calculate_accrued_interest(bond)
    clean_price = calculate_clean_price(dirty_price, accrued)

    vq = _make_validated_quote(
        bond,
        price_quote=PriceQuote(price=clean_price, price_type=PriceType.CLEAN),
        yield_quote=YieldQuote(annual_yield=true_yield),
    )
    result = evaluate_quote_for_bond(
        bond,
        vq,
        price_tolerance=Decimal("1e-10"),
        yield_tolerance=Decimal("1e-6"),
        strict_yield_consistency=True,
    )

    assert result.observed_clean_price == clean_price
    assert result.observed_dirty_price == dirty_price
    assert result.model_dirty_price == dirty_price
    assert result.model_clean_price == clean_price
    assert result.supplied_yield == true_yield
    assert result.implied_ytm is not None
    assert result.yield_difference == result.implied_ytm - true_yield
    assert result.price_difference == Decimal("0")
    assert result.is_yield_consistent is True


def test_evaluate_price_and_yield_inconsistent_quote_preserves_both_and_flags():
    bond = _make_bond()
    # Price corresponds to 10% YTM, but supplied yield claims 8%
    price_yield = Decimal("0.10")
    supplied_yield = Decimal("0.08")
    observed_dirty = price_bond(bond, price_yield)
    model_dirty = price_bond(bond, supplied_yield)

    vq = _make_validated_quote(
        bond,
        price_quote=PriceQuote(price=observed_dirty, price_type=PriceType.DIRTY),
        yield_quote=YieldQuote(annual_yield=supplied_yield),
    )

    result = evaluate_quote_for_bond(
        bond,
        vq,
        yield_tolerance=Decimal("1e-4"),
        strict_yield_consistency=False,
    )

    # Neither field is silently overwritten
    assert result.supplied_yield == supplied_yield
    assert result.implied_ytm is not None
    assert abs(result.implied_ytm - price_yield) < Decimal("1e-10")
    assert result.observed_dirty_price == observed_dirty
    assert result.model_dirty_price == model_dirty
    assert result.yield_difference == result.implied_ytm - supplied_yield
    assert result.yield_difference > Decimal("0")
    assert result.price_difference == observed_dirty - model_dirty
    assert result.price_difference < Decimal("0")
    assert result.is_yield_consistent is False

    # Strict mode rejects inconsistent quote
    with pytest.raises(ValueError, match="Inconsistent price and yield quote"):
        evaluate_quote_for_bond(
            bond,
            vq,
            yield_tolerance=Decimal("1e-4"),
            strict_yield_consistency=True,
        )


@pytest.mark.parametrize(
    "bad_status",
    [
        QuoteValidationStatus.STALE,
        QuoteValidationStatus.INVALID,
        QuoteValidationStatus.CURRENCY_MISMATCH,
        QuoteValidationStatus.DUPLICATE,
    ],
)
def test_rejects_non_valid_quote_status(bad_status: QuoteValidationStatus):
    bond = _make_bond()
    vq = _make_validated_quote(
        bond,
        price_quote=PriceQuote(price=Decimal("10000"), price_type=PriceType.DIRTY),
        status=bad_status,
    )
    with pytest.raises(ValueError, match="Cannot evaluate quote with status"):
        evaluate_quote_for_bond(bond, vq)


def test_rejects_instrument_id_and_currency_mismatch():
    bond = _make_bond(bond_id="BOND-INR-01", currency="INR")

    wrong_id_vq = _make_validated_quote(
        bond,
        instrument_id="OTHER-BOND",
        price_quote=PriceQuote(price=Decimal("10000")),
    )
    with pytest.raises(ValueError, match="Instrument mismatch"):
        evaluate_quote_for_bond(bond, wrong_id_vq)

    wrong_ccy_vq = _make_validated_quote(
        bond,
        currency="USD",
        price_quote=PriceQuote(price=Decimal("10000")),
    )
    with pytest.raises(ValueError, match="Currency mismatch"):
        evaluate_quote_for_bond(bond, wrong_ccy_vq)


@pytest.mark.parametrize(
    "bad_tol",
    [Decimal("0"), Decimal("-1e-6"), Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")],
)
def test_invalid_tolerances_raise_value_error(bad_tol: Decimal):
    bond = _make_bond()
    vq = _make_validated_quote(
        bond,
        price_quote=PriceQuote(price=Decimal("10000"), price_type=PriceType.DIRTY),
    )

    with pytest.raises(ValueError):
        evaluate_quote_for_bond(bond, vq, price_tolerance=bad_tol)

    with pytest.raises(ValueError):
        evaluate_quote_for_bond(bond, vq, yield_tolerance=bad_tol)


def test_invalid_parameter_types_raise_type_error():
    bond = _make_bond()
    vq = _make_validated_quote(
        bond,
        price_quote=PriceQuote(price=Decimal("10000"), price_type=PriceType.DIRTY),
    )

    with pytest.raises(TypeError):
        evaluate_quote_for_bond(bond, vq, price_tolerance=1e-8)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        evaluate_quote_for_bond(bond, vq, yield_tolerance=1e-6)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        evaluate_quote_for_bond(bond, vq, max_iterations=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        evaluate_quote_for_bond(bond, vq, max_iterations=0)
    with pytest.raises(TypeError):
        evaluate_quote_for_bond(bond, vq, strict_yield_consistency="yes")  # type: ignore[arg-type]


def test_zero_coupon_bond_quote_evaluation():
    zc_bond = _make_bond(
        bond_id="ZC-2026",
        coupon_rate=Decimal("0"),
        settlement_date=date(2024, 8, 15),
    )
    true_yield = Decimal("0.065")
    dirty_price = price_bond(zc_bond, true_yield)

    # Zero coupon has zero accrued interest, so clean == dirty
    vq = _make_validated_quote(
        zc_bond,
        price_quote=PriceQuote(price=dirty_price, price_type=PriceType.CLEAN),
        yield_quote=YieldQuote(annual_yield=true_yield),
    )
    result = evaluate_quote_for_bond(zc_bond, vq, strict_yield_consistency=True)

    assert result.accrued_interest == Decimal("0")
    assert result.observed_clean_price == result.observed_dirty_price == dirty_price
    assert result.model_clean_price == result.model_dirty_price == dirty_price
    assert result.implied_ytm is not None
    assert abs(result.implied_ytm - true_yield) < Decimal("1e-10")
    assert result.is_yield_consistent is True


def test_evaluate_quote_calculates_accrued_interest_once(monkeypatch: pytest.MonkeyPatch):
    bond = _make_bond()
    true_yield = Decimal("0.09")
    dirty_price = price_bond(bond, true_yield)
    accrued = calculate_accrued_interest(bond)
    clean_price = calculate_clean_price(dirty_price, accrued)

    call_count = 0
    original = calculate_accrued_interest

    def counted_accrued(b: Bond) -> Decimal:
        nonlocal call_count
        call_count += 1
        return original(b)

    monkeypatch.setattr(market_pricing_module, "calculate_accrued_interest", counted_accrued)

    vq = _make_validated_quote(
        bond,
        price_quote=PriceQuote(price=clean_price, price_type=PriceType.CLEAN),
        yield_quote=YieldQuote(annual_yield=true_yield),
    )
    result = evaluate_quote_for_bond(bond, vq)

    assert call_count == 1
    assert result.accrued_interest == accrued
    assert result.observed_dirty_price == dirty_price
    assert result.model_clean_price == clean_price
