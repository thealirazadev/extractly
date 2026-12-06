"""The record extracted from each invoice in examples/invoices."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class Invoice(BaseModel):
    invoice_number: str
    vendor: str = Field(description="The company that issued the invoice")
    issue_date: date
    due_date: date | None = None
    total: float = Field(description="Amount due, including tax")
    currency: Literal["USD", "EUR", "GBP", "PKR"]
    po_number: str | None = Field(None, description="The buyer's purchase order number")
