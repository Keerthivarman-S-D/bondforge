
from decimal import Decimal


def _validate_finite_decimal(value: Decimal, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, Decimal):
        raise TypeError(f"{name} must be a Decimal")
    if not value.is_finite():
        raise ValueError(f"{name} must be a finite Decimal")
    return value


def calculate_dirty_price(clean_price: Decimal, accrued_interest: Decimal) -> Decimal:
    """Return dirty (full) price as ``clean_price + accrued_interest``."""
    _validate_finite_decimal(clean_price, "clean_price")
    _validate_finite_decimal(accrued_interest, "accrued_interest")
    return clean_price + accrued_interest


def calculate_clean_price(dirty_price: Decimal, accrued_interest: Decimal) -> Decimal:
    """Return clean (quoted) price as ``dirty_price - accrued_interest``."""
    _validate_finite_decimal(dirty_price, "dirty_price")
    _validate_finite_decimal(accrued_interest, "accrued_interest")
    return dirty_price - accrued_interest
