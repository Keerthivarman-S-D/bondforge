from datetime import date
from decimal import Decimal
from enum import Enum

from pydantic import BaseModel, Field, model_validator

from bondforge.conventions.calendars import (
    BusinessDayConvention,
    HolidayCalendar,
)
from bondforge.models.market_data import (
    CurrencyCode,
    FinancialDecimal,
    NonEmptyStr,
)


class CouponFrequency(str, Enum):
    ANNUAL = "annual"
    SEMIANNUAL = "semiannual"
    QUARTERLY = "quarterly"
    MONTHLY = "monthly"


class DayCountConvention(str, Enum):
    ACT_365_FIXED = "ACT/365F"
    ACT_360 = "ACT/360"


class StubConvention(str, Enum):
    """Explicit stub-period handling when issue/maturity dates do not align."""

    NONE = "none"
    SHORT_FIRST = "short_first"
    LONG_FIRST = "long_first"
    SHORT_FINAL = "short_final"
    LONG_FINAL = "long_final"


class Bond(BaseModel):
    bond_id: NonEmptyStr
    issuer: NonEmptyStr

    face_value: FinancialDecimal = Field(gt=Decimal("0"))
    coupon_rate: FinancialDecimal = Field(ge=Decimal("0"), le=Decimal("1"))

    issue_date: date
    maturity_date: date
    settlement_date: date

    coupon_frequency: CouponFrequency
    day_count: DayCountConvention

    currency: CurrencyCode = "INR"

    end_of_month: bool = False
    stub_convention: StubConvention = StubConvention.NONE
    business_day_convention: BusinessDayConvention = (
        BusinessDayConvention.UNADJUSTED
    )
    holiday_calendar: HolidayCalendar | None = None

    @model_validator(mode="after")
    def validate_dates(self):
        if self.issue_date >= self.maturity_date:
            raise ValueError("Issue date must be before maturity")

        if self.settlement_date < self.issue_date:
            raise ValueError("Settlement cannot be before issue date")

        if self.settlement_date >= self.maturity_date:
            raise ValueError("Settlement must be before maturity")

        return self