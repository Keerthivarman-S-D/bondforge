from datetime import date
from decimal import Decimal

from pydantic import BaseModel, Field

from bondforge.models.market_data import FinancialDecimal


class CashFlow(BaseModel):
    payment_date: date
    interest_amount: FinancialDecimal = Field(ge=Decimal("0"))
    principal_amount: FinancialDecimal = Field(ge=Decimal("0"))
    total_amount: FinancialDecimal = Field(ge=Decimal("0"))