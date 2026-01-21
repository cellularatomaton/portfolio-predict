"""
Price data providers for Portfolio Predict.

Implements yfinance as primary provider with Stooq fallback,
handling splits, dividends, and data quality validation.
"""

import logging
from datetime import date, timedelta
from typing import List, Optional

import pandas as pd

from engine.providers.base import (
    BasePriceProvider,
    ProviderError,
    with_retry,
)

logger = logging.getLogger(__name__)


class YFinancePriceProvider(BasePriceProvider):
    """Price provider using Yahoo Finance via yfinance."""

    @property
    def name(self) -> str:
        return "yfinance"

    @with_retry(max_retries=3, base_delay=1.0)
    def fetch(
        self,
        tickers: List[str],
        start: date,
        end: date,
    ) -> pd.DataFrame:
        """Fetch price data from Yahoo Finance.

        Args:
            tickers: List of ticker symbols
            start: Start date
            end: End date (inclusive)

        Returns:
            DataFrame with OHLCV data
        """
        import yfinance as yf

        if not tickers:
            return pd.DataFrame()

        # yfinance end date is exclusive, add one day
        end_dt = end + timedelta(days=1)

        try:
            # Download data for all tickers
            data = yf.download(
                tickers=tickers,
                start=start.isoformat(),
                end=end_dt.isoformat(),
                auto_adjust=False,
                progress=False,
                threads=True,
            )

            if data.empty:
                logger.warning(f"No data returned for tickers: {tickers}")
                return pd.DataFrame()

            # Handle single vs multiple tickers
            if len(tickers) == 1:
                # Single ticker: columns are just OHLCV
                df = data.copy()
                df["ticker"] = tickers[0]
            else:
                # Multiple tickers: columns are MultiIndex
                frames = []
                for ticker in tickers:
                    if ticker in data.columns.get_level_values(1):
                        ticker_data = data.xs(ticker, axis=1, level=1).copy()
                        ticker_data["ticker"] = ticker
                        frames.append(ticker_data)

                if not frames:
                    return pd.DataFrame()

                df = pd.concat(frames, ignore_index=False)

            # Reset index to get date as column
            df = df.reset_index()

            # Standardize column names
            df = df.rename(
                columns={
                    "Date": "date",
                    "Open": "open",
                    "High": "high",
                    "Low": "low",
                    "Close": "close",
                    "Adj Close": "adj_close",
                    "Volume": "volume",
                }
            )

            # Ensure date is date type
            df["date"] = pd.to_datetime(df["date"]).dt.date

            # Select and order columns
            columns = ["ticker", "date", "open", "high", "low", "close", "adj_close", "volume"]
            df = df[columns]

            # Remove rows with all NaN prices
            price_cols = ["open", "high", "low", "close"]
            df = df.dropna(subset=price_cols, how="all")

            return df.sort_values(["ticker", "date"]).reset_index(drop=True)

        except Exception as e:
            logger.error(f"yfinance fetch error: {e}")
            raise ProviderError(f"Failed to fetch from yfinance: {e}")

    def supports_ticker(self, ticker: str) -> bool:
        """Check if ticker is supported by Yahoo Finance."""
        import yfinance as yf

        try:
            info = yf.Ticker(ticker).info
            return "symbol" in info or "shortName" in info
        except Exception:
            return False


class StooqPriceProvider(BasePriceProvider):
    """Price provider using Stooq via pandas_datareader."""

    @property
    def name(self) -> str:
        return "stooq"

    @with_retry(max_retries=3, base_delay=2.0)
    def fetch(
        self,
        tickers: List[str],
        start: date,
        end: date,
    ) -> pd.DataFrame:
        """Fetch price data from Stooq.

        Args:
            tickers: List of ticker symbols
            start: Start date
            end: End date

        Returns:
            DataFrame with OHLCV data
        """
        try:
            from pandas_datareader import data as pdr
        except ImportError:
            raise ProviderError(
                "pandas_datareader not installed. Install with: pip install pandas-datareader"
            )

        if not tickers:
            return pd.DataFrame()

        frames = []

        for ticker in tickers:
            try:
                # Stooq uses different ticker format for US stocks
                stooq_ticker = f"{ticker}.US" if "." not in ticker else ticker

                df = pdr.DataReader(
                    stooq_ticker,
                    "stooq",
                    start=start,
                    end=end,
                )

                if df.empty:
                    continue

                df = df.reset_index()
                df["ticker"] = ticker

                # Stooq returns data in reverse chronological order
                df = df.sort_values("Date")

                frames.append(df)

            except Exception as e:
                logger.warning(f"Stooq fetch error for {ticker}: {e}")
                continue

        if not frames:
            return pd.DataFrame()

        result = pd.concat(frames, ignore_index=True)

        # Standardize column names
        result = result.rename(
            columns={
                "Date": "date",
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Volume": "volume",
            }
        )

        # Stooq doesn't provide adjusted close, use close
        result["adj_close"] = result["close"]

        # Ensure date is date type
        result["date"] = pd.to_datetime(result["date"]).dt.date

        columns = ["ticker", "date", "open", "high", "low", "close", "adj_close", "volume"]
        result = result[columns]

        return result.sort_values(["ticker", "date"]).reset_index(drop=True)

    def supports_ticker(self, ticker: str) -> bool:
        """Check if ticker is supported by Stooq."""
        # Stooq supports most US tickers
        return True


class CompositePriceProvider(BasePriceProvider):
    """Composite provider with primary and fallback sources."""

    def __init__(
        self,
        primary: Optional[BasePriceProvider] = None,
        fallback: Optional[BasePriceProvider] = None,
    ):
        """Initialize composite provider.

        Args:
            primary: Primary price provider (default: YFinance)
            fallback: Fallback price provider (default: Stooq)
        """
        self._primary = primary or YFinancePriceProvider()
        self._fallback = fallback or StooqPriceProvider()

    @property
    def name(self) -> str:
        return f"composite({self._primary.name}+{self._fallback.name})"

    def fetch(
        self,
        tickers: List[str],
        start: date,
        end: date,
    ) -> pd.DataFrame:
        """Fetch from primary, falling back for missing tickers.

        Args:
            tickers: List of ticker symbols
            start: Start date
            end: End date

        Returns:
            DataFrame with OHLCV data
        """
        # Try primary first
        try:
            primary_df = self._primary.fetch(tickers, start, end)
        except ProviderError as e:
            logger.warning(f"Primary provider failed: {e}")
            primary_df = pd.DataFrame()

        # Find tickers with no data
        if primary_df.empty:
            missing_tickers = set(tickers)
        else:
            fetched_tickers = set(primary_df["ticker"].unique())
            missing_tickers = set(tickers) - fetched_tickers

        # Also check for tickers with insufficient data
        if not primary_df.empty:
            expected_days = (end - start).days * 0.6  # Expect at least 60% of days
            for ticker in list(fetched_tickers):
                ticker_rows = len(primary_df[primary_df["ticker"] == ticker])
                if ticker_rows < expected_days:
                    missing_tickers.add(ticker)

        # Try fallback for missing tickers
        fallback_df = pd.DataFrame()
        if missing_tickers:
            try:
                fallback_df = self._fallback.fetch(list(missing_tickers), start, end)
            except ProviderError as e:
                logger.warning(f"Fallback provider failed: {e}")

        # Combine results
        if primary_df.empty and fallback_df.empty:
            return pd.DataFrame()

        if primary_df.empty:
            return fallback_df

        if fallback_df.empty:
            return primary_df

        # Merge: prefer primary data, fill with fallback
        combined = pd.concat([primary_df, fallback_df], ignore_index=True)

        # Remove duplicates, keeping primary
        combined = combined.drop_duplicates(
            subset=["ticker", "date"], keep="first"
        )

        return combined.sort_values(["ticker", "date"]).reset_index(drop=True)

    def supports_ticker(self, ticker: str) -> bool:
        """Check if either provider supports the ticker."""
        return self._primary.supports_ticker(ticker) or self._fallback.supports_ticker(
            ticker
        )

    def fetch_incremental(
        self,
        tickers: List[str],
        last_dates: dict[str, date],
        end: date,
    ) -> pd.DataFrame:
        """Fetch only new data since last fetch.

        Args:
            tickers: List of ticker symbols
            last_dates: Dictionary mapping ticker to last fetched date
            end: End date

        Returns:
            DataFrame with new OHLCV data
        """
        frames = []

        for ticker in tickers:
            last = last_dates.get(ticker)
            if last:
                # Fetch from day after last date
                start = last + timedelta(days=1)
            else:
                # No previous data, fetch full history (default 3 years)
                start = end - timedelta(days=3 * 365)

            if start <= end:
                df = self.fetch([ticker], start, end)
                if not df.empty:
                    frames.append(df)

        if not frames:
            return pd.DataFrame()

        return pd.concat(frames, ignore_index=True)
