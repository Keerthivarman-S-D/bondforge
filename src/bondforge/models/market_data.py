from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, BeforeValidator, Field, model_validator


def _strip_non_empty(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("Value must be a string")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Value cannot be empty or whitespace")
    return cleaned


def _validate_currency(value: str) -> str:
    cleaned = _strip_non_empty(value).upper()
    if len(cleaned) != 3 or not cleaned.isalpha():
        raise ValueError("Currency must be a 3-letter alphabetic code")
    return cleaned


def _reject_float_or_bool(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("Boolean value is not valid for numeric financial fields")
    if isinstance(value, float):
        raise ValueError(
            "Float inputs are not permitted for financial values; use Decimal or str"
        )
    return value


def _validate_finite_decimal(value: Decimal) -> Decimal:
    if not value.is_finite():
        raise ValueError("Financial Decimal value must be finite")
    return value


def _validate_timezone_aware(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Timestamp must be timezone-aware")
    return value


NonEmptyStr = Annotated[str, AfterValidator(_strip_non_empty)]
CurrencyCode = Annotated[str, AfterValidator(_validate_currency)]
FinancialDecimal = Annotated[
    Decimal,
    BeforeValidator(_reject_float_or_bool),
    AfterValidator(_validate_finite_decimal),
]
QuoteTimestamp = Annotated[datetime, AfterValidator(_validate_timezone_aware)]


class PriceType(str, Enum):
    """Price quote convention."""

    CLEAN = "clean"
    DIRTY = "dirty"


class QuoteValidationStatus(str, Enum):
    """Validation outcome for a single market quote."""

    VALID = "valid"
    STALE = "stale"
    INVALID = "invalid"
    CURRENCY_MISMATCH = "currency_mismatch"
    DUPLICATE = "duplicate"


class DuplicateResolutionPolicy(str, Enum):
    """Deterministic strategy for resolving multiple valid quotes per instrument."""

    LATEST_TIMESTAMP = "latest_timestamp"
    HIGHEST_PRIORITY_SOURCE = "highest_priority_source"
    REJECT_ON_DUPLICATE = "reject_on_duplicate"


class MarketDataSource(BaseModel):
    """Origin and priority metadata for a market-data observation."""

    source_id: NonEmptyStr
    source_name: NonEmptyStr
    priority: int = Field(default=100, ge=0)
    metadata: dict[str, str] = Field(default_factory=dict)


class PriceQuote(BaseModel):
    """Quoted bond price with explicit clean/dirty convention."""

    price: FinancialDecimal = Field(gt=Decimal("0"))
    price_type: PriceType = PriceType.CLEAN


class YieldQuote(BaseModel):
    """Quoted annualized yield to maturity (as a decimal fraction, e.g. 0.08)."""

    annual_yield: FinancialDecimal = Field(gt=Decimal("-1"))


class MarketQuote(BaseModel):
    """Validated market-data observation for a bond instrument."""

    instrument_id: NonEmptyStr
    source: MarketDataSource
    timestamp: QuoteTimestamp
    currency: CurrencyCode
    price_quote: PriceQuote | None = None
    yield_quote: YieldQuote | None = None

    @model_validator(mode="after")
    def validate_has_quote_payload(self) -> "MarketQuote":
        if self.price_quote is None and self.yield_quote is None:
            raise ValueError(
                "MarketQuote must contain at least one of price_quote or yield_quote"
            )
        return self

    @property
    def timestamp_utc(self) -> datetime:
        """Return observation timestamp converted to UTC."""
        return self.timestamp.astimezone(timezone.utc)


class ValidatedQuote(BaseModel):
    """Result of validating a ``MarketQuote`` against valuation context."""

    quote: MarketQuote
    status: QuoteValidationStatus
    age_seconds: Decimal
    reasons: list[str] = Field(default_factory=list)


class QuoteIngestionError(BaseModel):
    """Schema or type validation error for a raw input record."""

    index: int
    instrument_id: str | None = None
    error: str
    raw_record: dict[str, Any]


class MarketDataSnapshot(BaseModel):
    """Deterministic collection of validated, flagged, and rejected quotes."""

    as_of: QuoteTimestamp
    accepted: dict[str, ValidatedQuote] = Field(default_factory=dict)
    flagged: list[ValidatedQuote] = Field(default_factory=list)
    raw_errors: list[QuoteIngestionError] = Field(default_factory=list)

    def get_quote(self, instrument_id: str) -> ValidatedQuote:
        """Return the accepted quote for ``instrument_id`` or raise KeyError."""
        if instrument_id not in self.accepted:
            raise KeyError(
                f"No valid market quote available for instrument '{instrument_id}'"
            )
        return self.accepted[instrument_id]
