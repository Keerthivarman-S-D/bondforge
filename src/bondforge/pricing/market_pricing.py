from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel

from bondforge.models.bond import Bond
from bondforge.models.market_data import (
    PriceQuote,
    PriceType,
    QuoteValidationStatus,
    ValidatedQuote,
)
from bondforge.pricing.accrued_interest import calculate_accrued_interest
from bondforge.pricing.analytics import calculate_ytm
from bondforge.pricing.bond_pricer import price_bond
from bondforge.pricing.price_conventions import (
    calculate_clean_price,
    calculate_dirty_price,
)


def _validate_positive_decimal(value: Decimal, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, Decimal):
        raise TypeError(f"{name} must be a Decimal")
    if not value.is_finite():
        raise ValueError(f"{name} must be a finite Decimal")
    if value <= Decimal("0"):
        raise ValueError(f"{name} must be greater than zero")
    return value


class MarketQuoteEvaluation(BaseModel):
    """Result of normalizing and pricing a validated market quote for a bond.

    All price amounts (``observed_clean_price``, ``observed_dirty_price``,
    ``model_clean_price``, ``model_dirty_price``, ``accrued_interest``, and
    ``price_difference``) are expressed in absolute currency units on the same
    scale as ``Bond.face_value`` (no per-100 par scaling is applied).
    """

    instrument_id: str
    currency: str
    source_id: str
    quote_timestamp: datetime
    accrued_interest: Decimal

    observed_clean_price: Decimal | None = None
    observed_dirty_price: Decimal | None = None
    model_clean_price: Decimal | None = None
    model_dirty_price: Decimal | None = None

    implied_ytm: Decimal | None = None
    supplied_yield: Decimal | None = None
    yield_difference: Decimal | None = None
    price_difference: Decimal | None = None
    is_yield_consistent: bool | None = None

    price_tolerance: Decimal | None = None
    yield_tolerance: Decimal | None = None


def _normalize_price_with_accrued(
    price_quote: PriceQuote,
    accrued_interest: Decimal,
) -> tuple[Decimal, Decimal]:
    if not isinstance(price_quote, PriceQuote):
        raise TypeError("price_quote must be a PriceQuote")

    if price_quote.price_type == PriceType.CLEAN:
        clean_price = price_quote.price
        dirty_price = calculate_dirty_price(clean_price, accrued_interest)
    elif price_quote.price_type == PriceType.DIRTY:
        dirty_price = price_quote.price
        clean_price = calculate_clean_price(dirty_price, accrued_interest)
    else:
        raise ValueError(f"Unsupported price_type: {price_quote.price_type!r}")

    return clean_price, dirty_price


def normalize_quote_prices(
    bond: Bond,
    price_quote: PriceQuote,
) -> tuple[Decimal, Decimal, Decimal]:
    """Normalize a ``PriceQuote`` into ``(clean_price, dirty_price, accrued_interest)``.

    Quote prices are treated as absolute currency amounts on the same scale as
    ``bond.face_value`` (no per-100 conversion).
    """
    if not isinstance(bond, Bond):
        raise TypeError("bond must be a Bond")
    if not isinstance(price_quote, PriceQuote):
        raise TypeError("price_quote must be a PriceQuote")

    accrued_interest = calculate_accrued_interest(bond)
    clean_price, dirty_price = _normalize_price_with_accrued(
        price_quote,
        accrued_interest,
    )
    return clean_price, dirty_price, accrued_interest


def evaluate_quote_for_bond(
    bond: Bond,
    validated_quote: ValidatedQuote,
    *,
    price_tolerance: Decimal = Decimal("1e-8"),
    yield_tolerance: Decimal = Decimal("1e-6"),
    max_iterations: int = 200,
    strict_yield_consistency: bool = False,
) -> MarketQuoteEvaluation:
    """Evaluate a validated market quote against ``bond`` using YTM and pricing.

    - **Price-only quote**: normalizes observed clean/dirty prices and solves
      ``implied_ytm`` from the observed dirty price; ``supplied_yield``,
      ``model_clean_price``, ``model_dirty_price``, and ``is_yield_consistent``
      are ``None``.
    - **Yield-only quote**: preserves ``supplied_yield`` and computes
      ``model_dirty_price`` and ``model_clean_price``; ``observed_*``,
      ``implied_ytm``, and ``is_yield_consistent`` are ``None``.
    - **Price-and-yield quote**: performs both, computing signed
      ``yield_difference = implied_ytm - supplied_yield`` and
      ``price_difference = observed_dirty_price - model_dirty_price``, checking
      ``abs(yield_difference) <= yield_tolerance``. Neither field is silently
      overwritten; when ``strict_yield_consistency=True``, inconsistency raises
      ``ValueError``.

    Quote prices are absolute currency amounts on the same scale as
    ``bond.face_value``.
    """
    if not isinstance(bond, Bond):
        raise TypeError("bond must be a Bond")
    if not isinstance(validated_quote, ValidatedQuote):
        raise TypeError("validated_quote must be a ValidatedQuote")
    if not isinstance(strict_yield_consistency, bool):
        raise TypeError("strict_yield_consistency must be a bool")

    _validate_positive_decimal(price_tolerance, "price_tolerance")
    _validate_positive_decimal(yield_tolerance, "yield_tolerance")

    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
        raise TypeError("max_iterations must be an integer")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")

    if validated_quote.status != QuoteValidationStatus.VALID:
        reason_detail = "; ".join(validated_quote.reasons) or "no reason provided"
        raise ValueError(
            f"Cannot evaluate quote with status '{validated_quote.status.value}': "
            f"{reason_detail}"
        )

    quote = validated_quote.quote
    if quote.instrument_id != bond.bond_id:
        raise ValueError(
            f"Instrument mismatch: quote instrument_id '{quote.instrument_id}' "
            f"does not match bond_id '{bond.bond_id}'"
        )

    bond_currency = bond.currency.strip().upper()
    if quote.currency != bond_currency:
        raise ValueError(
            f"Currency mismatch: quote currency '{quote.currency}' does not match "
            f"bond currency '{bond_currency}'"
        )

    accrued_interest = calculate_accrued_interest(bond)

    observed_clean_price: Decimal | None = None
    observed_dirty_price: Decimal | None = None
    implied_ytm: Decimal | None = None

    if quote.price_quote is not None:
        observed_clean_price, observed_dirty_price = _normalize_price_with_accrued(
            quote.price_quote,
            accrued_interest,
        )
        implied_ytm = calculate_ytm(
            bond,
            observed_dirty_price,
            tolerance=price_tolerance,
            max_iterations=max_iterations,
        )

    supplied_yield: Decimal | None = None
    model_dirty_price: Decimal | None = None
    model_clean_price: Decimal | None = None

    if quote.yield_quote is not None:
        supplied_yield = quote.yield_quote.annual_yield
        model_dirty_price = price_bond(bond, supplied_yield)
        model_clean_price = calculate_clean_price(model_dirty_price, accrued_interest)

    yield_difference: Decimal | None = None
    price_difference: Decimal | None = None
    is_yield_consistent: bool | None = None

    if (
        implied_ytm is not None
        and supplied_yield is not None
        and observed_dirty_price is not None
        and model_dirty_price is not None
    ):
        yield_difference = implied_ytm - supplied_yield
        price_difference = observed_dirty_price - model_dirty_price
        is_yield_consistent = abs(yield_difference) <= yield_tolerance

        if strict_yield_consistency and not is_yield_consistent:
            raise ValueError(
                f"Inconsistent price and yield quote for '{bond.bond_id}': "
                f"implied_ytm ({implied_ytm}) differs from supplied_yield "
                f"({supplied_yield}) by {abs(yield_difference)}, exceeding "
                f"yield_tolerance ({yield_tolerance})"
            )

    return MarketQuoteEvaluation(
        instrument_id=bond.bond_id,
        currency=bond_currency,
        source_id=quote.source.source_id,
        quote_timestamp=quote.timestamp,
        accrued_interest=accrued_interest,
        observed_clean_price=observed_clean_price,
        observed_dirty_price=observed_dirty_price,
        model_clean_price=model_clean_price,
        model_dirty_price=model_dirty_price,
        implied_ytm=implied_ytm,
        supplied_yield=supplied_yield,
        yield_difference=yield_difference,
        price_difference=price_difference,
        is_yield_consistent=is_yield_consistent,
        price_tolerance=price_tolerance if implied_ytm is not None else None,
        yield_tolerance=yield_tolerance if is_yield_consistent is not None else None,
    )
