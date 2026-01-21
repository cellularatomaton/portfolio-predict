# Adding Custom Data Providers

This guide explains how to add custom data providers to Portfolio Predict.

## Provider Types

Portfolio Predict supports three types of data providers:

1. **Price Providers**: Historical OHLCV data
2. **Polymarket Providers**: Prediction market data
3. **Enrichment Providers**: Sector, fundamental, and metadata

## Price Provider

### Interface

```python
from abc import ABC, abstractmethod
from datetime import date
from typing import List
import pandas as pd

class BasePriceProvider(ABC):
    """Base interface for price data providers."""

    @abstractmethod
    def fetch(
        self,
        tickers: List[str],
        start: date,
        end: date,
    ) -> pd.DataFrame:
        """
        Fetch historical price data.

        Args:
            tickers: List of ticker symbols
            start: Start date (inclusive)
            end: End date (inclusive)

        Returns:
            DataFrame with columns:
                - ticker: str
                - date: date
                - open: float
                - high: float
                - low: float
                - close: float
                - adj_close: float
                - volume: int
        """
        pass

    @abstractmethod
    def supports_ticker(self, ticker: str) -> bool:
        """Check if this provider supports the given ticker."""
        pass
```

### Example: Alpha Vantage Provider

```python
from datetime import date
from typing import List
import pandas as pd
import requests

from engine.providers.base import BasePriceProvider


class AlphaVantageProvider(BasePriceProvider):
    """Price provider using Alpha Vantage API."""

    BASE_URL = "https://www.alphavantage.co/query"

    def __init__(self, api_key: str):
        self.api_key = api_key

    def fetch(
        self,
        tickers: List[str],
        start: date,
        end: date,
    ) -> pd.DataFrame:
        records = []

        for ticker in tickers:
            data = self._fetch_ticker(ticker, start, end)
            records.extend(data)

        return pd.DataFrame(records)

    def _fetch_ticker(
        self,
        ticker: str,
        start: date,
        end: date,
    ) -> List[dict]:
        params = {
            "function": "TIME_SERIES_DAILY_ADJUSTED",
            "symbol": ticker,
            "outputsize": "full",
            "apikey": self.api_key,
        }

        response = requests.get(self.BASE_URL, params=params)
        data = response.json()

        records = []
        time_series = data.get("Time Series (Daily)", {})

        for date_str, values in time_series.items():
            d = date.fromisoformat(date_str)
            if start <= d <= end:
                records.append({
                    "ticker": ticker,
                    "date": d,
                    "open": float(values["1. open"]),
                    "high": float(values["2. high"]),
                    "low": float(values["3. low"]),
                    "close": float(values["4. close"]),
                    "adj_close": float(values["5. adjusted close"]),
                    "volume": int(values["6. volume"]),
                })

        return records

    def supports_ticker(self, ticker: str) -> bool:
        # Alpha Vantage supports most US equities and ETFs
        return True
```

### Registration

Add your provider to the factory in `engine/providers/__init__.py`:

```python
from .alpha_vantage import AlphaVantageProvider

def get_price_provider(name: str, **kwargs) -> BasePriceProvider:
    providers = {
        "yfinance": YFinancePriceProvider,
        "stooq": StooqPriceProvider,
        "alpha_vantage": AlphaVantageProvider,
    }

    if name not in providers:
        raise ValueError(f"Unknown provider: {name}")

    return providers[name](**kwargs)
```

### Configuration

Update your `portfolio.yaml`:

```yaml
providers:
  price_provider: alpha_vantage
  alpha_vantage_api_key: ${ALPHA_VANTAGE_API_KEY}
```

## Polymarket Provider

### Interface

```python
class BasePolymarketProvider(ABC):
    """Base interface for prediction market data providers."""

    @abstractmethod
    def fetch_markets(
        self,
        active_only: bool = True,
    ) -> List[Dict]:
        """
        Fetch available markets.

        Returns:
            List of market dictionaries with:
                - market_id: str
                - title: str
                - description: str
                - end_date: datetime
                - outcomes: List[str]
        """
        pass

    @abstractmethod
    def fetch_prices(
        self,
        market_id: str,
        start: date,
        end: date,
    ) -> pd.DataFrame:
        """
        Fetch historical prices for a market.

        Returns:
            DataFrame with columns:
                - market_id: str
                - timestamp: datetime
                - outcome: str
                - price: float (0-1 probability)
                - volume: float
        """
        pass
```

### Example: Kalshi Provider

```python
import httpx
from datetime import date, datetime
from typing import Dict, List
import pandas as pd

from engine.providers.base import BasePolymarketProvider


class KalshiProvider(BasePolymarketProvider):
    """Provider for Kalshi prediction market data."""

    BASE_URL = "https://trading-api.kalshi.com/trade-api/v2"

    def __init__(self, api_key: str = None):
        self.api_key = api_key

    def fetch_markets(self, active_only: bool = True) -> List[Dict]:
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        with httpx.Client() as client:
            response = client.get(
                f"{self.BASE_URL}/markets",
                headers=headers,
                params={"status": "open" if active_only else "all"},
            )
            response.raise_for_status()
            data = response.json()

        markets = []
        for market in data.get("markets", []):
            markets.append({
                "market_id": market["ticker"],
                "title": market["title"],
                "description": market.get("rules_secondary", ""),
                "end_date": datetime.fromisoformat(
                    market["close_time"].replace("Z", "+00:00")
                ),
                "outcomes": ["Yes", "No"],
            })

        return markets

    def fetch_prices(
        self,
        market_id: str,
        start: date,
        end: date,
    ) -> pd.DataFrame:
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        with httpx.Client() as client:
            response = client.get(
                f"{self.BASE_URL}/markets/{market_id}/history",
                headers=headers,
                params={
                    "min_ts": int(datetime.combine(start, datetime.min.time()).timestamp()),
                    "max_ts": int(datetime.combine(end, datetime.max.time()).timestamp()),
                },
            )
            response.raise_for_status()
            data = response.json()

        records = []
        for point in data.get("history", []):
            records.append({
                "market_id": market_id,
                "timestamp": datetime.fromtimestamp(point["ts"]),
                "outcome": "Yes",
                "price": point["yes_price"] / 100,  # Convert cents to dollars
                "volume": point.get("volume", 0),
            })

        return pd.DataFrame(records)
```

## Enrichment Provider

### Interface

```python
class BaseEnrichmentProvider(ABC):
    """Base interface for enrichment data providers."""

    @abstractmethod
    def get_sector(self, ticker: str) -> Optional[str]:
        """Get GICS sector for a ticker."""
        pass

    @abstractmethod
    def get_industry(self, ticker: str) -> Optional[str]:
        """Get GICS industry for a ticker."""
        pass

    @abstractmethod
    def get_holdings(self, ticker: str) -> Optional[Dict]:
        """Get ETF holdings breakdown."""
        pass

    @abstractmethod
    def get_fundamentals(self, ticker: str) -> Optional[Dict]:
        """Get fundamental data (PE, market cap, etc.)."""
        pass
```

### Example: FMP Provider

```python
import httpx
from typing import Dict, Optional

from engine.providers.base import BaseEnrichmentProvider


class FMPEnrichmentProvider(BaseEnrichmentProvider):
    """Enrichment provider using Financial Modeling Prep API."""

    BASE_URL = "https://financialmodelingprep.com/api/v3"

    def __init__(self, api_key: str):
        self.api_key = api_key
        self._cache: Dict[str, Dict] = {}

    def _fetch_profile(self, ticker: str) -> Optional[Dict]:
        if ticker in self._cache:
            return self._cache[ticker]

        with httpx.Client() as client:
            response = client.get(
                f"{self.BASE_URL}/profile/{ticker}",
                params={"apikey": self.api_key},
            )

            if response.status_code != 200:
                return None

            data = response.json()
            if not data:
                return None

            self._cache[ticker] = data[0]
            return self._cache[ticker]

    def get_sector(self, ticker: str) -> Optional[str]:
        profile = self._fetch_profile(ticker)
        return profile.get("sector") if profile else None

    def get_industry(self, ticker: str) -> Optional[str]:
        profile = self._fetch_profile(ticker)
        return profile.get("industry") if profile else None

    def get_holdings(self, ticker: str) -> Optional[Dict]:
        with httpx.Client() as client:
            response = client.get(
                f"{self.BASE_URL}/etf-holder/{ticker}",
                params={"apikey": self.api_key},
            )

            if response.status_code != 200:
                return None

            data = response.json()
            if not data:
                return None

            return {
                "top_holdings": [
                    {"ticker": h["asset"], "weight": h["weightPercentage"]}
                    for h in data[:10]
                ],
                "total_holdings": len(data),
            }

    def get_fundamentals(self, ticker: str) -> Optional[Dict]:
        profile = self._fetch_profile(ticker)
        if not profile:
            return None

        return {
            "market_cap": profile.get("mktCap"),
            "pe_ratio": profile.get("peRatio"),
            "beta": profile.get("beta"),
            "dividend_yield": profile.get("lastDiv"),
        }
```

## Testing Your Provider

Create tests in `tests/test_providers.py`:

```python
import pytest
from datetime import date
from unittest.mock import MagicMock, patch

from engine.providers.alpha_vantage import AlphaVantageProvider


class TestAlphaVantageProvider:
    """Tests for Alpha Vantage provider."""

    @patch("requests.get")
    def test_fetch_single_ticker(self, mock_get):
        # Mock response
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "Time Series (Daily)": {
                "2023-01-03": {
                    "1. open": "100.0",
                    "2. high": "101.0",
                    "3. low": "99.0",
                    "4. close": "100.5",
                    "5. adjusted close": "100.5",
                    "6. volume": "1000000",
                },
            }
        }
        mock_get.return_value = mock_response

        provider = AlphaVantageProvider(api_key="test_key")
        result = provider.fetch(
            tickers=["SPY"],
            start=date(2023, 1, 1),
            end=date(2023, 1, 10),
        )

        assert len(result) == 1
        assert result.iloc[0]["ticker"] == "SPY"
        assert result.iloc[0]["close"] == 100.5

    def test_supports_ticker(self):
        provider = AlphaVantageProvider(api_key="test_key")
        assert provider.supports_ticker("SPY")
        assert provider.supports_ticker("AAPL")
```

## Best Practices

### Error Handling

```python
def fetch(self, tickers: List[str], start: date, end: date) -> pd.DataFrame:
    records = []

    for ticker in tickers:
        try:
            data = self._fetch_ticker(ticker, start, end)
            records.extend(data)
        except requests.RequestException as e:
            logger.warning(f"Failed to fetch {ticker}: {e}")
            continue  # Skip failed tickers

    return pd.DataFrame(records)
```

### Rate Limiting

```python
import time
from functools import wraps

def rate_limit(calls_per_minute: int):
    min_interval = 60.0 / calls_per_minute
    last_call = [0.0]

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            elapsed = time.time() - last_call[0]
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)
            result = func(*args, **kwargs)
            last_call[0] = time.time()
            return result
        return wrapper
    return decorator

class AlphaVantageProvider(BasePriceProvider):
    @rate_limit(calls_per_minute=5)  # Free tier limit
    def _fetch_ticker(self, ticker: str, start: date, end: date):
        ...
```

### Caching

```python
from functools import lru_cache

class CachedProvider(BasePriceProvider):
    @lru_cache(maxsize=100)
    def _fetch_ticker_cached(self, ticker: str, start: date, end: date):
        return self._fetch_ticker(ticker, start, end)
```

### Incremental Updates

```python
def fetch_incremental(
    self,
    ticker: str,
    last_date: date,
) -> pd.DataFrame:
    """Fetch only new data since last_date."""
    return self.fetch(
        tickers=[ticker],
        start=last_date + timedelta(days=1),
        end=date.today(),
    )
```
