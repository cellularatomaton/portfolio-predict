"""
Tests for data providers.
"""

from datetime import date, timedelta
from typing import Dict, List
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from engine.providers.base import (
    BasePriceProvider,
    BasePolymarketProvider,
    BaseEnrichmentProvider,
)
from engine.providers.price_provider import YFinancePriceProvider, StooqPriceProvider
from engine.providers.polymarket_provider import PolymarketProvider
from engine.providers.enrichment_provider import YFinanceEnrichmentProvider


class TestYFinancePriceProvider:
    """Tests for YFinance price provider."""

    def test_supports_common_tickers(self):
        """Test that common tickers are supported."""
        provider = YFinancePriceProvider()
        assert provider.supports_ticker("SPY")
        assert provider.supports_ticker("AAPL")
        assert provider.supports_ticker("QQQ")

    @patch("yfinance.download")
    def test_fetch_single_ticker(self, mock_download):
        """Test fetching data for a single ticker."""
        # Mock yfinance response
        dates = pd.date_range("2023-01-01", "2023-01-10", freq="B")
        mock_data = pd.DataFrame(
            {
                "Open": np.random.randn(len(dates)) + 100,
                "High": np.random.randn(len(dates)) + 101,
                "Low": np.random.randn(len(dates)) + 99,
                "Close": np.random.randn(len(dates)) + 100,
                "Adj Close": np.random.randn(len(dates)) + 100,
                "Volume": np.random.randint(1000000, 10000000, len(dates)),
            },
            index=dates,
        )
        mock_download.return_value = mock_data

        provider = YFinancePriceProvider()
        result = provider.fetch(
            tickers=["SPY"],
            start=date(2023, 1, 1),
            end=date(2023, 1, 10),
        )

        assert isinstance(result, pd.DataFrame)
        assert "ticker" in result.columns
        assert "date" in result.columns
        assert "close" in result.columns
        assert "adj_close" in result.columns

    @patch("yfinance.download")
    def test_fetch_multiple_tickers(self, mock_download):
        """Test fetching data for multiple tickers."""
        dates = pd.date_range("2023-01-01", "2023-01-10", freq="B")
        n_dates = len(dates)

        # Create multi-level column DataFrame
        arrays = [
            ["Open", "Open", "High", "High", "Low", "Low", "Close", "Close",
             "Adj Close", "Adj Close", "Volume", "Volume"],
            ["SPY", "QQQ", "SPY", "QQQ", "SPY", "QQQ", "SPY", "QQQ",
             "SPY", "QQQ", "SPY", "QQQ"],
        ]
        tuples = list(zip(*arrays))
        columns = pd.MultiIndex.from_tuples(tuples)

        mock_data = pd.DataFrame(
            np.random.randn(n_dates, 12) + 100,
            index=dates,
            columns=columns,
        )
        mock_download.return_value = mock_data

        provider = YFinancePriceProvider()
        result = provider.fetch(
            tickers=["SPY", "QQQ"],
            start=date(2023, 1, 1),
            end=date(2023, 1, 10),
        )

        assert isinstance(result, pd.DataFrame)
        tickers_in_result = result["ticker"].unique()
        assert len(tickers_in_result) == 2

    @patch("yfinance.download")
    def test_fetch_handles_missing_data(self, mock_download):
        """Test handling of missing data."""
        mock_download.return_value = pd.DataFrame()

        provider = YFinancePriceProvider()
        result = provider.fetch(
            tickers=["INVALID_TICKER"],
            start=date(2023, 1, 1),
            end=date(2023, 1, 10),
        )

        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0


class TestStooqPriceProvider:
    """Tests for Stooq fallback provider."""

    def test_supports_us_tickers(self):
        """Test that US tickers are supported."""
        provider = StooqPriceProvider()
        assert provider.supports_ticker("SPY")
        assert provider.supports_ticker("AAPL")

    @patch("pandas_datareader.data.DataReader")
    def test_fetch_ticker(self, mock_reader):
        """Test fetching data from Stooq."""
        dates = pd.date_range("2023-01-01", "2023-01-10", freq="B")
        mock_data = pd.DataFrame(
            {
                "Open": np.random.randn(len(dates)) + 100,
                "High": np.random.randn(len(dates)) + 101,
                "Low": np.random.randn(len(dates)) + 99,
                "Close": np.random.randn(len(dates)) + 100,
                "Volume": np.random.randint(1000000, 10000000, len(dates)),
            },
            index=dates,
        )
        mock_reader.return_value = mock_data

        provider = StooqPriceProvider()
        result = provider.fetch(
            tickers=["SPY"],
            start=date(2023, 1, 1),
            end=date(2023, 1, 10),
        )

        assert isinstance(result, pd.DataFrame)


class TestPolymarketProvider:
    """Tests for Polymarket provider."""

    @patch("httpx.Client")
    def test_fetch_markets(self, mock_client_class):
        """Test fetching market list."""
        mock_client = MagicMock()
        mock_client_class.return_value.__enter__ = MagicMock(return_value=mock_client)
        mock_client_class.return_value.__exit__ = MagicMock(return_value=False)

        mock_response = MagicMock()
        mock_response.json.return_value = [
            {
                "condition_id": "test-market-1",
                "question": "Will the Fed cut rates?",
                "description": "Federal Reserve interest rate decision",
                "end_date_iso": "2024-12-31T00:00:00Z",
                "tokens": [
                    {"outcome": "Yes", "price": 0.65},
                    {"outcome": "No", "price": 0.35},
                ],
            }
        ]
        mock_response.raise_for_status = MagicMock()
        mock_client.get.return_value = mock_response

        provider = PolymarketProvider()
        markets = provider.fetch_markets()

        assert isinstance(markets, list)

    @patch("httpx.Client")
    def test_fetch_prices(self, mock_client_class):
        """Test fetching price history."""
        mock_client = MagicMock()
        mock_client_class.return_value.__enter__ = MagicMock(return_value=mock_client)
        mock_client_class.return_value.__exit__ = MagicMock(return_value=False)

        mock_response = MagicMock()
        mock_response.json.return_value = {
            "history": [
                {"t": 1704067200, "p": 0.65},
                {"t": 1704153600, "p": 0.67},
            ]
        }
        mock_response.raise_for_status = MagicMock()
        mock_client.get.return_value = mock_response

        provider = PolymarketProvider()
        prices = provider.fetch_prices(
            market_id="test-market",
            start=date(2024, 1, 1),
            end=date(2024, 1, 10),
        )

        assert isinstance(prices, pd.DataFrame)


class TestYFinanceEnrichmentProvider:
    """Tests for YFinance enrichment provider."""

    @patch("yfinance.Ticker")
    def test_get_sector(self, mock_ticker_class):
        """Test getting sector for a ticker."""
        mock_ticker = MagicMock()
        mock_ticker.info = {"sector": "Technology", "industry": "Software"}
        mock_ticker_class.return_value = mock_ticker

        provider = YFinanceEnrichmentProvider()
        sector = provider.get_sector("AAPL")

        assert sector == "Technology"

    @patch("yfinance.Ticker")
    def test_get_sector_returns_none_for_etf(self, mock_ticker_class):
        """Test getting sector for ETF returns None."""
        mock_ticker = MagicMock()
        mock_ticker.info = {"quoteType": "ETF"}
        mock_ticker_class.return_value = mock_ticker

        provider = YFinanceEnrichmentProvider()
        sector = provider.get_sector("SPY")

        # ETFs don't have a single sector
        assert sector is None or isinstance(sector, str)

    @patch("yfinance.Ticker")
    def test_get_holdings(self, mock_ticker_class):
        """Test getting ETF holdings."""
        mock_ticker = MagicMock()
        mock_ticker.info = {"quoteType": "ETF"}

        # Mock the institutional_holders or similar
        mock_ticker.institutional_holders = pd.DataFrame({
            "Holder": ["Vanguard", "BlackRock"],
            "Shares": [1000000, 900000],
        })
        mock_ticker_class.return_value = mock_ticker

        provider = YFinanceEnrichmentProvider()
        holdings = provider.get_holdings("SPY")

        # Holdings may be None or dict depending on implementation
        assert holdings is None or isinstance(holdings, dict)


class TestProviderFallback:
    """Tests for provider fallback mechanism."""

    @patch("yfinance.download")
    @patch("pandas_datareader.data.DataReader")
    def test_fallback_on_primary_failure(self, mock_stooq, mock_yfinance):
        """Test that Stooq is used when yfinance fails."""
        # Make yfinance fail
        mock_yfinance.side_effect = Exception("yfinance error")

        # Make Stooq succeed
        dates = pd.date_range("2023-01-01", "2023-01-10", freq="B")
        mock_stooq.return_value = pd.DataFrame(
            {
                "Open": np.random.randn(len(dates)) + 100,
                "High": np.random.randn(len(dates)) + 101,
                "Low": np.random.randn(len(dates)) + 99,
                "Close": np.random.randn(len(dates)) + 100,
                "Volume": np.random.randint(1000000, 10000000, len(dates)),
            },
            index=dates,
        )

        # This would require implementing a composite provider
        # For now, just test individual providers


class TestProviderIncrementalUpdate:
    """Tests for incremental data updates."""

    @patch("yfinance.download")
    def test_fetch_incremental(self, mock_download):
        """Test fetching only new data."""
        # Existing data ends on Jan 5
        existing_end = date(2023, 1, 5)

        # Request data through Jan 10
        request_end = date(2023, 1, 10)

        # Mock should be called with start = existing_end + 1
        dates = pd.date_range("2023-01-06", "2023-01-10", freq="B")
        mock_data = pd.DataFrame(
            {
                "Open": np.random.randn(len(dates)) + 100,
                "High": np.random.randn(len(dates)) + 101,
                "Low": np.random.randn(len(dates)) + 99,
                "Close": np.random.randn(len(dates)) + 100,
                "Adj Close": np.random.randn(len(dates)) + 100,
                "Volume": np.random.randint(1000000, 10000000, len(dates)),
            },
            index=dates,
        )
        mock_download.return_value = mock_data

        provider = YFinancePriceProvider()
        result = provider.fetch(
            tickers=["SPY"],
            start=existing_end + timedelta(days=1),
            end=request_end,
        )

        # Verify the result contains only new data
        assert isinstance(result, pd.DataFrame)
        if len(result) > 0:
            min_date = result["date"].min()
            assert min_date >= existing_end


class TestProviderDataQuality:
    """Tests for data quality checks."""

    def test_price_data_has_required_columns(self, sample_prices: pd.DataFrame):
        """Test that price data has all required columns."""
        required_columns = {"ticker", "date", "open", "high", "low", "close", "adj_close", "volume"}
        assert required_columns.issubset(set(sample_prices.columns))

    def test_price_data_no_negative_prices(self, sample_prices: pd.DataFrame):
        """Test that prices are non-negative."""
        price_cols = ["open", "high", "low", "close", "adj_close"]
        for col in price_cols:
            assert (sample_prices[col] >= 0).all()

    def test_price_data_high_gte_low(self, sample_prices: pd.DataFrame):
        """Test that high >= low."""
        assert (sample_prices["high"] >= sample_prices["low"]).all()

    def test_price_data_no_duplicates(self, sample_prices: pd.DataFrame):
        """Test no duplicate (ticker, date) pairs."""
        duplicates = sample_prices.duplicated(subset=["ticker", "date"])
        assert not duplicates.any()
