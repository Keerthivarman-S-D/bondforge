from datetime import date
from decimal import Decimal

from pydantic import BaseModel, Field


class CashFlow(BaseModel):
    payment_date: date
    interest_amount: Decimal = Field(ge=0)
    principal_amount: Decimal = Field(ge=0)
    total_amount: Decimal = Field(ge=0)