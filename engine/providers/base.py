"""
Abstract base classes for data providers.

Defines interfaces for price, Polymarket, and enrichment providers
with common error handling and retry logic.
"""

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date
from typing import Any, Callable, Dict, List, Optional, TypeVar

import pandas as pd


class ProviderError(Exception):
    """Base exception for provider errors."""

    pass


class RateLimitError(ProviderError):
    """Exception for rate limit errors."""

    def __init__(self, message: str, retry_after: Optional[float] = None):
        super().__init__(message)
        self.retry_after = retry_after


class DataQualityError(ProviderError):
    """Exception for data quality issues."""

    pass


@dataclass
class FetchResult:
    """Result of a data fetch operation."""

    data: pd.DataFrame
    source: str
    fetch_time: float
    rows_fetched: int
    warnings: List[str]

    @property
    def success(self) -> bool:
        """Check if fetch was successful."""
        return not self.data.empty


T = TypeVar("T")


def with_retry(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    exponential_base: float = 2.0,
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Decorator for retry logic with exponential backoff.

    Args:
        max_retries: Maximum number of retry attempts
        base_delay: Initial delay in seconds
        max_delay: Maximum delay in seconds
        exponential_base: Base for exponential backoff

    Returns:
        Decorated function
    """

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        def wrapper(*args: Any, **kwargs: Any) -> T:
            last_exception: Optional[Exception] = None

            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except RateLimitError as e:
                    last_exception = e
                    delay = e.retry_after or min(
                        base_delay * (exponential_base**attempt), max_delay
                    )
                    if attempt < max_retries:
                        time.sleep(delay)
                except ProviderError as e:
                    last_exception = e
                    if attempt < max_retries:
                        delay = min(
                            base_delay * (exponential_base**attempt), max_delay
                        )
                        time.sleep(delay)

            raise last_exception or ProviderError("Max retries exceeded")

        return wrapper

    return decorator


class BasePriceProvider(ABC):
    """Abstract base class for price data providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider name."""
        ...

    @abstractmethod
    def fetch(
        self,
        tickers: List[str],
        start: date,
        end: date,
    ) -> pd.DataFrame:
        """Fetch price data for tickers.

        Args:
            tickers: List of ticker symbols
            start: Start date
            end: End date

        Returns:
            DataFrame with columns: ticker, date, open, high, low, close, adj_close, volume

        Raises:
            ProviderError: If fetch fails
        """
        ...

    @abstractmethod
    def supports_ticker(self, ticker: str) -> bool:
        """Check if provider supports a ticker.

        Args:
            ticker: Ticker symbol

        Returns:
            True if supported
        """
        ...

    def validate_data(self, df: pd.DataFrame) -> List[str]:
        """Validate fetched price data.

        Args:
            df: Price data DataFrame

        Returns:
            List of validation warnings
        """
        warnings = []

        if df.empty:
            return ["No data returned"]

        required_columns = ["ticker", "date", "open", "high", "low", "close", "volume"]
        missing = set(required_columns) - set(df.columns)
        if missing:
            warnings.append(f"Missing columns: {missing}")

        # Check for negative prices
        price_cols = ["open", "high", "low", "close"]
        for col in price_cols:
            if col in df.columns and (df[col] < 0).any():
                warnings.append(f"Negative values in {col}")

        # Check for high < low
        if "high" in df.columns and "low" in df.columns:
            invalid = df["high"] < df["low"]
            if invalid.any():
                warnings.append(f"High < Low for {invalid.sum()} rows")

        return warnings


class BasePolymarketProvider(ABC):
    """Abstract base class for Polymarket data providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider name."""
        ...

    @abstractmethod
    def fetch_markets(
        self,
        categories: Optional[List[str]] = None,
        active_only: bool = True,
    ) -> List[Dict[str, Any]]:
        """Fetch available markets.

        Args:
            categories: Filter by categories
            active_only: Only return active markets

        Returns:
            List of market metadata dictionaries
        """
        ...

    @abstractmethod
    def fetch_prices(
        self,
        market_id: str,
        start: date,
        end: date,
        outcome: str = "YES",
    ) -> pd.DataFrame:
        """Fetch historical prices for a market.

        Args:
            market_id: Market identifier
            start: Start date
            end: End date
            outcome: Outcome type (YES/NO)

        Returns:
            DataFrame with columns: market_id, timestamp, outcome, price, volume
        """
        ...

    @abstractmethod
    def get_market_metadata(self, market_id: str) -> Dict[str, Any]:
        """Get metadata for a specific market.

        Args:
            market_id: Market identifier

        Returns:
            Dictionary with market metadata
        """
        ...

    def get_market_quality(self, market_id: str) -> Dict[str, float]:
        """Get quality metrics for a market.

        Args:
            market_id: Market identifier

        Returns:
            Dictionary with quality metrics
        """
        metadata = self.get_market_metadata(market_id)

        return {
            "volume_score": min(1.0, metadata.get("total_volume", 0) / 100000),
            "liquidity_score": min(1.0, metadata.get("liquidity", 0) / 10000),
            "activity_score": 1.0 if metadata.get("is_active", False) else 0.0,
        }


class BaseEnrichmentProvider(ABC):
    """Abstract base class for enrichment data providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider name."""
        ...

    @abstractmethod
    def get_sector(self, ticker: str) -> Optional[str]:
        """Get sector classification for a ticker.

        Args:
            ticker: Ticker symbol

        Returns:
            Sector name or None if unknown
        """
        ...

    @abstractmethod
    def get_industry(self, ticker: str) -> Optional[str]:
        """Get industry classification for a ticker.

        Args:
            ticker: Ticker symbol

        Returns:
            Industry name or None if unknown
        """
        ...

    @abstractmethod
    def get_holdings(self, ticker: str) -> Optional[Dict[str, float]]:
        """Get holdings breakdown for an ETF.

        Args:
            ticker: ETF ticker symbol

        Returns:
            Dictionary mapping holding ticker to weight, or None if not an ETF
        """
        ...

    @abstractmethod
    def get_info(self, ticker: str) -> Dict[str, Any]:
        """Get general information for a ticker.

        Args:
            ticker: Ticker symbol

        Returns:
            Dictionary with ticker information
        """
        ...

    def get_sector_breakdown(self, ticker: str) -> Optional[Dict[str, float]]:
        """Get sector breakdown for an ETF.

        Args:
            ticker: ETF ticker symbol

        Returns:
            Dictionary mapping sector to weight, or None if not available
        """
        # Default implementation: derive from holdings
        holdings = self.get_holdings(ticker)
        if not holdings:
            return None

        sector_weights: Dict[str, float] = {}
        for holding_ticker, weight in holdings.items():
            sector = self.get_sector(holding_ticker)
            if sector:
                sector_weights[sector] = sector_weights.get(sector, 0) + weight

        return sector_weights if sector_weights else None
