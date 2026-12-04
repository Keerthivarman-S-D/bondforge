from datetime import date
from decimal import Decimal
from enum import Enum

from pydantic import BaseModel, Field, model_validator

from bondforge.models.bond import DayCountConvention
from bondforge.models.market_data import (
    CurrencyCode,
    FinancialDecimal,
    MarketDataSource,
    NonEmptyStr,
    QuoteTimestamp,
)


class CompoundingConvention(str, Enum):
    """Compounding convention for zero-coupon yield curve rates."""

    CONTINUOUS = "continuous"
    ANNUAL = "annual"
    SEMIANNUAL = "semiannual"


class InterpolationMethod(str, Enum):
    """Supported interpolation methods between yield curve tenors."""

    LINEAR = "linear"


class ExtrapolationPolicy(str, Enum):
    """Policy for tenors outside the available yield curve range."""

    REJECT = "reject"
    FLAT = "flat"


class YieldCurvePoint(BaseModel):
    """Single zero-coupon rate observation at a positive tenor in years."""

    tenor_years: FinancialDecimal = Field(gt=Decimal("0"))
    zero_rate: FinancialDecimal


class YieldCurve(BaseModel):
    """Zero-coupon (spot) yield curve for discounting cash flows.

    Note: A ``YieldCurve`` represents spot/zero rates at maturities in years
    from ``as_of_date`` rather than a collection of coupon-bond YTMs.
    """

    curve_id: NonEmptyStr
    currency: CurrencyCode
    as_of_date: date
    day_count: DayCountConvention = DayCountConvention.ACT_365_FIXED
    compounding: CompoundingConvention = CompoundingConvention.CONTINUOUS
    interpolation: InterpolationMethod = InterpolationMethod.LINEAR
    extrapolation: ExtrapolationPolicy = ExtrapolationPolicy.REJECT
    points: list[YieldCurvePoint] = Field(min_length=1)
    source: MarketDataSource | None = None
    timestamp: QuoteTimestamp | None = None

    @model_validator(mode="after")
    def validate_curve(self) -> "YieldCurve":
        if self.day_count not in (
            DayCountConvention.ACT_365_FIXED,
            DayCountConvention.ACT_360,
        ):
            raise ValueError(f"Unsupported day-count convention: {self.day_count!r}")

        seen_tenors: set[Decimal] = set()
        prev_tenor: Decimal | None = None

        for point in self.points:
            tenor = point.tenor_years
            if tenor in seen_tenors:
                raise ValueError(f"Duplicate curve tenor: {tenor}")
            seen_tenors.add(tenor)

            if prev_tenor is not None and tenor < prev_tenor:
                raise ValueError(
                    "Curve points must be strictly sorted in ascending tenor order "
                    f"({prev_tenor} followed by {tenor})"
                )
            prev_tenor = tenor

            if self.compounding == CompoundingConvention.ANNUAL:
                if Decimal("1") + point.zero_rate <= Decimal("0"):
                    raise ValueError(
                        "ANNUAL compounding requires 1 + zero_rate > 0 "
                        f"(got {point.zero_rate})"
                    )
            elif self.compounding == CompoundingConvention.SEMIANNUAL:
                if Decimal("1") + point.zero_rate / Decimal("2") <= Decimal("0"):
                    raise ValueError(
                        "SEMIANNUAL compounding requires 1 + zero_rate / 2 > 0 "
                        f"(got {point.zero_rate})"
                    )

        return self


class DiscountFactor(BaseModel):
    """Interpolated zero rate and discount factor for a specific tenor."""

    tenor_years: FinancialDecimal = Field(ge=Decimal("0"))
    zero_rate: FinancialDecimal
    discount_factor: FinancialDecimal = Field(gt=Decimal("0"))


class DiscountedCashFlow(BaseModel):
    """Per-cash-flow curve discounting breakdown."""

    payment_date: date
    tenor_years: FinancialDecimal = Field(gt=Decimal("0"))
    zero_rate: FinancialDecimal
    discount_factor: FinancialDecimal = Field(gt=Decimal("0"))
    cashflow_amount: FinancialDecimal = Field(ge=Decimal("0"))
    present_value: FinancialDecimal = Field(ge=Decimal("0"))


class CurvePricingResult(BaseModel):
    """Detailed bond valuation produced from a zero-coupon yield curve."""

    curve_id: NonEmptyStr
    as_of_date: date
    dirty_price: FinancialDecimal
    clean_price: FinancialDecimal
    accrued_interest: FinancialDecimal
    cashflows: list[DiscountedCashFlow]


class ForwardRate(BaseModel):
    """Implied forward interest rate between ``start_tenor`` and ``end_tenor``."""

    curve_id: NonEmptyStr
    start_tenor: FinancialDecimal = Field(ge=Decimal("0"))
    end_tenor: FinancialDecimal
    forward_rate: FinancialDecimal
    compounding: CompoundingConvention

    @model_validator(mode="after")
    def validate_tenors(self) -> "ForwardRate":
        if self.end_tenor <= self.start_tenor:
            raise ValueError(
                "end_tenor must be strictly greater than start_tenor "
                f"(got start_tenor={self.start_tenor}, end_tenor={self.end_tenor})"
            )
        return self


class KeyRateDurationNode(BaseModel):
    """Key-rate sensitivity metrics for a single yield-curve node."""

    tenor_years: FinancialDecimal = Field(gt=Decimal("0"))
    base_zero_rate: FinancialDecimal
    up_price: FinancialDecimal
    down_price: FinancialDecimal
    key_rate_duration: FinancialDecimal
    key_rate_dv01: FinancialDecimal


class KeyRateDurationResult(BaseModel):
    """Node-level key-rate durations and DV01s across a yield curve."""

    curve_id: NonEmptyStr
    base_price: FinancialDecimal = Field(gt=Decimal("0"))
    bump_size: FinancialDecimal = Field(gt=Decimal("0"))
    nodes: list[KeyRateDurationNode]
    total_key_rate_duration: FinancialDecimal
    total_node_dv01: FinancialDecimal


class CurveDV01Result(BaseModel):
    """Parallel yield-curve duration and DV01 via central bump-and-revalue."""

    curve_id: NonEmptyStr
    base_price: FinancialDecimal = Field(gt=Decimal("0"))
    bump_size: FinancialDecimal = Field(gt=Decimal("0"))
    up_price: FinancialDecimal
    down_price: FinancialDecimal
    parallel_duration: FinancialDecimal
    curve_dv01: FinancialDecimal
