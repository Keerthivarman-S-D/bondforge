from datetime import date, timedelta
from enum import Enum

from pydantic import BaseModel, Field, model_validator


class BusinessDayConvention(str, Enum):
    """Supported business-day adjustment conventions for payment dates."""

    UNADJUSTED = "unadjusted"
    FOLLOWING = "following"
    MODIFIED_FOLLOWING = "modified_following"
    PRECEDING = "preceding"


class HolidayCalendar(BaseModel):
    """Configurable holiday calendar for business-day determination.

    When no holiday calendar is supplied to schedule functions, the default
    fallback treats Saturdays and Sundays (weekdays 5 and 6) as non-business
    days with an empty holiday set (no country-specific holidays hardcoded).
    """

    name: str = "default"
    holidays: frozenset[date] = Field(default_factory=frozenset)
    weekend_days: frozenset[int] = Field(
        default_factory=lambda: frozenset({5, 6})
    )

    @model_validator(mode="after")
    def validate_calendar(self) -> "HolidayCalendar":
        if any(day < 0 or day > 6 for day in self.weekend_days):
            raise ValueError("weekend_days must contain weekday integers in 0..6")
        if len(self.weekend_days) >= 7:
            raise ValueError(
                "weekend_days cannot mark all 7 days of the week as non-business"
            )
        return self


_DEFAULT_WEEKEND_CALENDAR = HolidayCalendar()
_MAX_ADJUSTMENT_DAYS = 366


def is_business_day(
    target_date: date,
    calendar: HolidayCalendar | None = None,
) -> bool:
    """Return True if ``target_date`` is neither a weekend nor a holiday."""
    effective_calendar = calendar or _DEFAULT_WEEKEND_CALENDAR
    if target_date.weekday() in effective_calendar.weekend_days:
        return False
    return target_date not in effective_calendar.holidays


def _step_to_business_day(
    start_date: date,
    step_days: int,
    calendar: HolidayCalendar,
) -> date:
    candidate = start_date
    for _ in range(_MAX_ADJUSTMENT_DAYS):
        if is_business_day(candidate, calendar):
            return candidate
        candidate += timedelta(days=step_days)
    raise ValueError(
        f"Unable to find a business day within {_MAX_ADJUSTMENT_DAYS} days of {start_date}"
    )


def adjust_business_day(
    target_date: date,
    convention: BusinessDayConvention,
    calendar: HolidayCalendar | None = None,
) -> date:
    """Adjust ``target_date`` according to ``convention`` and ``calendar``."""
    effective_calendar = calendar or _DEFAULT_WEEKEND_CALENDAR

    if convention == BusinessDayConvention.UNADJUSTED:
        return target_date

    if convention == BusinessDayConvention.FOLLOWING:
        return _step_to_business_day(target_date, 1, effective_calendar)

    if convention == BusinessDayConvention.PRECEDING:
        return _step_to_business_day(target_date, -1, effective_calendar)

    if convention == BusinessDayConvention.MODIFIED_FOLLOWING:
        following_date = _step_to_business_day(target_date, 1, effective_calendar)
        if (
            following_date.year != target_date.year
            or following_date.month != target_date.month
        ):
            return _step_to_business_day(target_date, -1, effective_calendar)
        return following_date

    raise ValueError(f"Unsupported business-day convention: {convention!r}")
