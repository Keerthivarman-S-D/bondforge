from collections import defaultdict
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Mapping, Sequence

from pydantic import ValidationError

from bondforge.models.bond import Bond
from bondforge.models.market_data import (
    DuplicateResolutionPolicy,
    MarketDataSnapshot,
    MarketQuote,
    QuoteIngestionError,
    QuoteValidationStatus,
    ValidatedQuote,
)
from bondforge.pricing.bond_pricer import FREQUENCY_MAP


def _ensure_aware_datetime(value: datetime, label: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{label} must be a timezone-aware datetime")
    return value


def _timedelta_to_decimal_seconds(delta: timedelta) -> Decimal:
    total_whole_seconds = delta.days * 86400 + delta.seconds
    return Decimal(total_whole_seconds) + (
        Decimal(delta.microseconds) / Decimal(1_000_000)
    )


def _canonical_quote_tiebreak_key(validated: ValidatedQuote) -> tuple[Any, ...]:
    """Return a stable, cross-process canonical sort key for quote tie-breaking."""
    quote = validated.quote
    metadata_key = tuple(sorted(quote.source.metadata.items()))
    price_key = (
        (
            0,
            quote.price_quote.price,
            str(quote.price_quote.price),
            quote.price_quote.price_type.value,
        )
        if quote.price_quote is not None
        else (1, Decimal("0"), "", "")
    )
    yield_key = (
        (0, quote.yield_quote.annual_yield, str(quote.yield_quote.annual_yield))
        if quote.yield_quote is not None
        else (1, Decimal("0"), "")
    )
    offset = quote.timestamp.utcoffset()
    offset_seconds = int(offset.total_seconds()) if offset is not None else 0
    return (
        quote.source.source_id,
        quote.source.source_name,
        metadata_key,
        quote.currency,
        price_key,
        yield_key,
        offset_seconds,
        quote.timestamp.isoformat(),
        quote.instrument_id,
    )


def parse_market_quote(raw_record: MarketQuote | Mapping[str, Any]) -> MarketQuote:
    """Validate and parse a ``MarketQuote`` from a mapping or quote object."""
    if isinstance(raw_record, MarketQuote):
        return raw_record
    if isinstance(raw_record, Mapping):
        return MarketQuote.model_validate(raw_record)
    raise TypeError("Market quote record must be a MarketQuote or mapping")


def validate_quote(
    quote: MarketQuote,
    *,
    as_of: datetime,
    max_age: timedelta | None = None,
    expected_bond: Bond | None = None,
) -> ValidatedQuote:
    """Validate a ``MarketQuote`` against valuation time, staleness, and bond terms."""
    aware_as_of = _ensure_aware_datetime(as_of, "as_of")

    if max_age is not None and max_age < timedelta(0):
        raise ValueError("max_age cannot be negative")

    age_delta = aware_as_of.astimezone(timezone.utc) - quote.timestamp_utc
    age_seconds = _timedelta_to_decimal_seconds(age_delta)

    invalid_reasons: list[str] = []
    mismatch_reasons: list[str] = []
    stale_reasons: list[str] = []

    if age_delta < timedelta(0):
        invalid_reasons.append(
            f"Quote timestamp ({quote.timestamp.isoformat()}) is in the future "
            f"relative to as_of ({aware_as_of.isoformat()})"
        )

    if expected_bond is not None:
        if quote.instrument_id != expected_bond.bond_id:
            invalid_reasons.append(
                f"Instrument identifier '{quote.instrument_id}' does not match "
                f"expected bond '{expected_bond.bond_id}'"
            )

        expected_currency = expected_bond.currency.strip().upper()
        if quote.currency != expected_currency:
            mismatch_reasons.append(
                f"Quote currency '{quote.currency}' does not match bond currency "
                f"'{expected_currency}'"
            )

        if quote.yield_quote is not None:
            if expected_bond.coupon_frequency not in FREQUENCY_MAP:
                invalid_reasons.append(
                    f"Unsupported coupon frequency on bond '{expected_bond.bond_id}': "
                    f"{expected_bond.coupon_frequency}"
                )
            else:
                payments_per_year = FREQUENCY_MAP[expected_bond.coupon_frequency]
                periodic_yield = quote.yield_quote.annual_yield / Decimal(
                    payments_per_year
                )
                if Decimal("1") + periodic_yield <= Decimal("0"):
                    invalid_reasons.append(
                        "Yield quote produces non-positive periodic discount base "
                        f"(1 + periodic_yield = {Decimal('1') + periodic_yield})"
                    )

    if max_age is not None and age_delta > max_age:
        stale_reasons.append(
            f"Quote age ({age_delta}) exceeds max_age ({max_age})"
        )

    reasons = invalid_reasons + mismatch_reasons + stale_reasons

    if invalid_reasons:
        status = QuoteValidationStatus.INVALID
    elif mismatch_reasons:
        status = QuoteValidationStatus.CURRENCY_MISMATCH
    elif stale_reasons:
        status = QuoteValidationStatus.STALE
    else:
        status = QuoteValidationStatus.VALID

    return ValidatedQuote(
        quote=quote,
        status=status,
        age_seconds=age_seconds,
        reasons=reasons,
    )


def _select_preferred_quote(
    candidates: list[ValidatedQuote],
    policy: DuplicateResolutionPolicy,
) -> tuple[ValidatedQuote, list[ValidatedQuote]]:
    if len(candidates) == 1:
        return candidates[0], []

    if policy == DuplicateResolutionPolicy.REJECT_ON_DUPLICATE:
        instrument_id = candidates[0].quote.instrument_id
        raise ValueError(
            f"Duplicate valid quotes found for instrument '{instrument_id}' "
            f"({len(candidates)} observations)"
        )

    ordered = list(candidates)
    if policy == DuplicateResolutionPolicy.LATEST_TIMESTAMP:
        ordered.sort(
            key=lambda item: (
                item.quote.source.priority,
                _canonical_quote_tiebreak_key(item),
            )
        )
        ordered.sort(key=lambda item: item.quote.timestamp_utc, reverse=True)
    elif policy == DuplicateResolutionPolicy.HIGHEST_PRIORITY_SOURCE:
        ordered.sort(key=_canonical_quote_tiebreak_key)
        ordered.sort(key=lambda item: item.quote.timestamp_utc, reverse=True)
        ordered.sort(key=lambda item: item.quote.source.priority)
    else:
        raise ValueError(f"Unsupported duplicate resolution policy: {policy!r}")

    winner = ordered[0]
    superseded: list[ValidatedQuote] = []
    for loser in ordered[1:]:
        superseded.append(
            ValidatedQuote(
                quote=loser.quote,
                status=QuoteValidationStatus.DUPLICATE,
                age_seconds=loser.age_seconds,
                reasons=[
                    f"Superseded by duplicate policy '{policy.value}' "
                    f"(selected source='{winner.quote.source.source_id}', "
                    f"timestamp='{winner.quote.timestamp.isoformat()}')"
                ],
            )
        )
    return winner, superseded


def ingest_market_data(
    records: Sequence[MarketQuote | Mapping[str, Any]],
    *,
    as_of: datetime,
    max_age: timedelta | None = None,
    bonds: Mapping[str, Bond] | None = None,
    duplicate_policy: DuplicateResolutionPolicy = DuplicateResolutionPolicy.LATEST_TIMESTAMP,
    strict: bool = False,
) -> MarketDataSnapshot:
    """Ingest, validate, and deterministically resolve a batch of market quotes."""
    aware_as_of = _ensure_aware_datetime(as_of, "as_of")

    if not isinstance(duplicate_policy, DuplicateResolutionPolicy):
        raise ValueError(
            f"Unsupported duplicate resolution policy: {duplicate_policy!r}"
        )

    valid_by_instrument: dict[str, list[ValidatedQuote]] = defaultdict(list)
    flagged: list[ValidatedQuote] = []
    raw_errors: list[QuoteIngestionError] = []

    for index, record in enumerate(records):
        try:
            quote = parse_market_quote(record)
        except (ValidationError, ValueError, TypeError) as exc:
            if strict:
                raise ValueError(f"Invalid market quote at index {index}: {exc}") from exc
            raw_id = (
                str(record["instrument_id"])
                if isinstance(record, Mapping) and record.get("instrument_id") is not None
                else None
            )
            raw_dict = dict(record) if isinstance(record, Mapping) else {"value": repr(record)}
            raw_errors.append(
                QuoteIngestionError(
                    index=index,
                    instrument_id=raw_id,
                    error=str(exc),
                    raw_record=raw_dict,
                )
            )
            continue

        if bonds is not None and quote.instrument_id not in bonds:
            base_validated = validate_quote(
                quote,
                as_of=aware_as_of,
                max_age=max_age,
                expected_bond=None,
            )
            validated = ValidatedQuote(
                quote=quote,
                status=QuoteValidationStatus.INVALID,
                age_seconds=base_validated.age_seconds,
                reasons=[
                    f"Unknown instrument '{quote.instrument_id}': not found in supplied bond registry",
                    *base_validated.reasons,
                ],
            )
        else:
            expected_bond = bonds.get(quote.instrument_id) if bonds is not None else None
            validated = validate_quote(
                quote,
                as_of=aware_as_of,
                max_age=max_age,
                expected_bond=expected_bond,
            )

        if validated.status == QuoteValidationStatus.VALID:
            valid_by_instrument[quote.instrument_id].append(validated)
        else:
            if strict:
                raise ValueError(
                    f"Quote for '{quote.instrument_id}' failed validation "
                    f"({validated.status.value}): {'; '.join(validated.reasons)}"
                )
            flagged.append(validated)

    accepted: dict[str, ValidatedQuote] = {}
    for instrument_id in sorted(valid_by_instrument.keys()):
        winner, superseded = _select_preferred_quote(
            valid_by_instrument[instrument_id],
            duplicate_policy,
        )
        accepted[instrument_id] = winner
        flagged.extend(superseded)

    flagged.sort(
        key=lambda item: (
            item.quote.instrument_id,
            item.quote.timestamp_utc,
            item.quote.source.priority,
            item.status.value,
            _canonical_quote_tiebreak_key(item),
            tuple(item.reasons),
        )
    )

    return MarketDataSnapshot(
        as_of=aware_as_of,
        accepted=accepted,
        flagged=flagged,
        raw_errors=raw_errors,
    )


def resolve_quote_for_bond(
    bond: Bond,
    quotes: Sequence[MarketQuote | Mapping[str, Any]],
    *,
    as_of: datetime,
    max_age: timedelta | None = None,
    duplicate_policy: DuplicateResolutionPolicy = DuplicateResolutionPolicy.LATEST_TIMESTAMP,
) -> ValidatedQuote:
    """Resolve the single valid market quote for ``bond`` or raise ``ValueError``."""
    matching_records: list[MarketQuote | Mapping[str, Any]] = []
    for record in quotes:
        instrument_id = (
            record.instrument_id
            if isinstance(record, MarketQuote)
            else record.get("instrument_id")
            if isinstance(record, Mapping)
            else None
        )
        if instrument_id == bond.bond_id:
            matching_records.append(record)

    if not matching_records:
        raise ValueError(f"No market quotes found for bond '{bond.bond_id}'")

    snapshot = ingest_market_data(
        matching_records,
        as_of=as_of,
        max_age=max_age,
        bonds={bond.bond_id: bond},
        duplicate_policy=duplicate_policy,
        strict=False,
    )

    if bond.bond_id not in snapshot.accepted:
        detail_parts = [
            f"{item.status.value}: {'; '.join(item.reasons)}"
            for item in snapshot.flagged
        ] + [f"parse_error: {err.error}" for err in snapshot.raw_errors]
        raise ValueError(
            f"No valid market quote available for bond '{bond.bond_id}' "
            f"({'; '.join(detail_parts)})"
        )

    return snapshot.accepted[bond.bond_id]
