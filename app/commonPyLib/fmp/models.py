from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class _KwargsModel:
    """
    Lightweight stand-in for the original typed models.

    The chart pipeline only needs attribute access for a small subset of fields.
    These classes intentionally accept arbitrary keyword args so upstream API
    responses won't break imports if extra fields are present.
    """

    def __init__(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            setattr(self, k, v)


@dataclass(slots=True)
class HistoricalPriceItem:
    date: str | None = None
    open: float | None = None
    high: float | None = None
    low: float | None = None
    close: float | None = None
    changePercent1D: float | None = None
    volume: float | None = None


@dataclass(slots=True)
class QuoteItem:
    symbol: str | None = None


@dataclass(slots=True)
class Quotes:
    items: list[dict[str, Any]] | list[QuoteItem] | None = None


@dataclass(slots=True)
class PrePostMarketQuoteItem:
    symbol: str | None = None


@dataclass(slots=True)
class PrePostMarketQuotes:
    items: list[dict[str, Any]] | list[PrePostMarketQuoteItem] | None = None


# The remaining models are currently only used for optional endpoints.
# Keep them importable so `commonPyLib.fmp` works end-to-end.
UnderlyingProfile = _KwargsModel
FinancialGrowthItem = _KwargsModel
FmpDcf = _KwargsModel
CompanyRevenueProductSegmentation = _KwargsModel

IncomeStatement = _KwargsModel
BalanceSheet = _KwargsModel
CashFlowStatement = _KwargsModel
UnderlyingFincStatement = _KwargsModel

