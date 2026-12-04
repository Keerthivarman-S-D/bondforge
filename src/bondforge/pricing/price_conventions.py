
from decimal import Decimal

from bondforge.models.bond import Bond
from bondforge.pricing.accrued_interest import calculate_accrued_interest


def calculate_dirty_price(clean_price: Decimal, accrued_interest: Decimal) -> Decimal:
    return clean_price + accrued_interest


def calculate_clean_price(dirty_price: Decimal, accrued_interest: Decimal) -> Decimal:
    return dirty_price - accrued_interest
