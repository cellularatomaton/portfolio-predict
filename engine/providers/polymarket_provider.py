"""
Polymarket data provider for Portfolio Predict.

Fetches market metadata and historical prices from Polymarket's
CLOB API for prediction market signals.
"""

import logging
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional

import httpx
import pandas as pd

from engine.providers.base import (
    BasePolymarketProvider,
    ProviderError,
    RateLimitError,
    with_retry,
)

logger = logging.getLogger(__name__)


class PolymarketProvider(BasePolymarketProvider):
    """Provider for Polymarket prediction market data."""

    DEFAULT_BASE_URL = "https://clob.polymarket.com"
    GAMMA_API_URL = "https://gamma-api.polymarket.com"

    def __init__(
        self,
        base_url: Optional[str] = None,
        timeout: int = 30,
    ):
        """Initialize Polymarket provider.

        Args:
            base_url: API base URL (default: CLOB API)
            timeout: Request timeout in seconds
        """
        self.base_url = base_url or self.DEFAULT_BASE_URL
        self.gamma_url = self.GAMMA_API_URL
        self.timeout = timeout
        self._client = httpx.Client(timeout=timeout)
        self._market_cache: Dict[str, Dict[str, Any]] = {}

    @property
    def name(self) -> str:
        return "polymarket"

    def close(self) -> None:
        """Close HTTP client."""
        self._client.close()

    def __enter__(self) -> "PolymarketProvider":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    @with_retry(max_retries=3, base_delay=1.0)
    def fetch_markets(
        self,
        categories: Optional[List[str]] = None,
        active_only: bool = True,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Fetch available prediction markets.

        Args:
            categories: Filter by categories (e.g., ['economics', 'politics'])
            active_only: Only return active markets
            limit: Maximum number of markets to return

        Returns:
            List of market metadata dictionaries
        """
        try:
            # Use Gamma API for market discovery
            params: Dict[str, Any] = {
                "limit": limit,
                "active": active_only,
            }

            if categories:
                # Gamma API uses tags for categories
                params["tag"] = ",".join(categories)

            response = self._client.get(
                f"{self.gamma_url}/markets",
                params=params,
            )

            if response.status_code == 429:
                raise RateLimitError("Rate limited", retry_after=60)

            response.raise_for_status()
            data = response.json()

            markets = []
            for item in data:
                market = self._parse_market_metadata(item)
                markets.append(market)
                self._market_cache[market["market_id"]] = market

            return markets

        except httpx.HTTPError as e:
            raise ProviderError(f"Failed to fetch markets: {e}")

    @with_retry(max_retries=3, base_delay=1.0)
    def fetch_prices(
        self,
        market_id: str,
        start: date,
        end: date,
        outcome: str = "YES",
        resolution: str = "day",
    ) -> pd.DataFrame:
        """Fetch historical price data for a market.

        Args:
            market_id: Market identifier (condition_id or slug)
            start: Start date
            end: End date
            outcome: Outcome type (YES/NO)
            resolution: Time resolution ('hour', 'day')

        Returns:
            DataFrame with columns: market_id, timestamp, outcome, price, volume
        """
        try:
            # Convert dates to timestamps
            start_ts = int(datetime.combine(start, datetime.min.time()).timestamp())
            end_ts = int(datetime.combine(end, datetime.max.time()).timestamp())

            # Try CLOB API for price history
            params = {
                "market": market_id,
                "startTs": start_ts,
                "endTs": end_ts,
                "fidelity": 1440 if resolution == "day" else 60,  # Minutes
            }

            response = self._client.get(
                f"{self.base_url}/prices-history",
                params=params,
            )

            if response.status_code == 429:
                raise RateLimitError("Rate limited", retry_after=60)

            if response.status_code == 404:
                logger.warning(f"No price history for market: {market_id}")
                return pd.DataFrame()

            response.raise_for_status()
            data = response.json()

            if not data or "history" not in data:
                return pd.DataFrame()

            records = []
            for entry in data["history"]:
                timestamp = datetime.fromtimestamp(entry["t"])
                price = entry.get("p", 0.5)

                records.append(
                    {
                        "market_id": market_id,
                        "timestamp": timestamp,
                        "outcome": outcome,
                        "price": price,
                        "volume": entry.get("v", 0),
                    }
                )

            df = pd.DataFrame(records)

            if df.empty:
                return df

            # Ensure proper types
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df["price"] = df["price"].astype(float)
            df["volume"] = df["volume"].astype(float)

            return df.sort_values("timestamp").reset_index(drop=True)

        except httpx.HTTPError as e:
            raise ProviderError(f"Failed to fetch prices for {market_id}: {e}")

    @with_retry(max_retries=3, base_delay=1.0)
    def get_market_metadata(self, market_id: str) -> Dict[str, Any]:
        """Get metadata for a specific market.

        Args:
            market_id: Market identifier

        Returns:
            Dictionary with market metadata
        """
        # Check cache first
        if market_id in self._market_cache:
            return self._market_cache[market_id]

        try:
            # Try Gamma API first
            response = self._client.get(
                f"{self.gamma_url}/markets/{market_id}"
            )

            if response.status_code == 404:
                # Try CLOB API
                response = self._client.get(
                    f"{self.base_url}/markets/{market_id}"
                )

            if response.status_code == 429:
                raise RateLimitError("Rate limited", retry_after=60)

            response.raise_for_status()
            data = response.json()

            metadata = self._parse_market_metadata(data)
            self._market_cache[market_id] = metadata

            return metadata

        except httpx.HTTPError as e:
            raise ProviderError(f"Failed to fetch market metadata for {market_id}: {e}")

    def _parse_market_metadata(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Parse market metadata from API response.

        Args:
            data: Raw API response

        Returns:
            Standardized metadata dictionary
        """
        # Handle different API response formats
        market_id = data.get("condition_id") or data.get("id") or data.get("slug", "")

        # Parse resolution date
        resolution_date = None
        end_date_str = data.get("end_date_iso") or data.get("endDate")
        if end_date_str:
            try:
                resolution_date = datetime.fromisoformat(
                    end_date_str.replace("Z", "+00:00")
                ).date()
            except (ValueError, AttributeError):
                pass

        return {
            "market_id": market_id,
            "title": data.get("question") or data.get("title", ""),
            "description": data.get("description", ""),
            "category": data.get("category") or data.get("tag", ""),
            "resolution_date": resolution_date,
            "total_volume": float(data.get("volume", 0) or data.get("volumeNum", 0)),
            "liquidity": float(data.get("liquidity", 0) or data.get("liquidityNum", 0)),
            "is_active": data.get("active", True) or data.get("closed") is False,
            "outcomes": data.get("outcomes", ["YES", "NO"]),
            "current_price": float(data.get("outcomePrices", [0.5])[0] if data.get("outcomePrices") else 0.5),
        }

    def search_markets(
        self,
        query: str,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """Search markets by keyword.

        Args:
            query: Search query
            limit: Maximum results

        Returns:
            List of matching markets
        """
        try:
            response = self._client.get(
                f"{self.gamma_url}/markets",
                params={
                    "query": query,
                    "limit": limit,
                },
            )

            if response.status_code == 429:
                raise RateLimitError("Rate limited", retry_after=60)

            response.raise_for_status()
            data = response.json()

            return [self._parse_market_metadata(item) for item in data]

        except httpx.HTTPError as e:
            raise ProviderError(f"Search failed: {e}")

    def get_daily_prices(
        self,
        market_id: str,
        start: date,
        end: date,
        outcome: str = "YES",
    ) -> pd.DataFrame:
        """Get daily closing prices for a market.

        Aggregates intraday data to daily OHLC.

        Args:
            market_id: Market identifier
            start: Start date
            end: End date
            outcome: Outcome type

        Returns:
            DataFrame with daily prices
        """
        # Fetch raw prices
        df = self.fetch_prices(market_id, start, end, outcome)

        if df.empty:
            return df

        # Add date column
        df["date"] = df["timestamp"].dt.date

        # Aggregate to daily
        daily = df.groupby(["market_id", "date", "outcome"]).agg(
            {
                "price": ["first", "max", "min", "last"],
                "volume": "sum",
            }
        )

        daily.columns = ["open", "high", "low", "close", "volume"]
        daily = daily.reset_index()

        return daily

    def get_active_markets_for_sectors(
        self,
        sector_keywords: Dict[str, List[str]],
        min_volume: float = 10000,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Find active markets related to sectors.

        Args:
            sector_keywords: Mapping of sector to search keywords
            min_volume: Minimum market volume

        Returns:
            Dictionary mapping sector to relevant markets
        """
        sector_markets: Dict[str, List[Dict[str, Any]]] = {}

        for sector, keywords in sector_keywords.items():
            markets = []

            for keyword in keywords:
                try:
                    results = self.search_markets(keyword, limit=10)
                    for market in results:
                        if market["total_volume"] >= min_volume and market["is_active"]:
                            markets.append(market)
                except ProviderError as e:
                    logger.warning(f"Search failed for {keyword}: {e}")

            # Deduplicate by market_id
            seen = set()
            unique_markets = []
            for m in markets:
                if m["market_id"] not in seen:
                    seen.add(m["market_id"])
                    unique_markets.append(m)

            sector_markets[sector] = unique_markets

        return sector_markets
