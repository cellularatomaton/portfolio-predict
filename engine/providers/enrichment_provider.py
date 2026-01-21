"""
Enrichment data providers for Portfolio Predict.

Provides sector classifications, industry data, ETF holdings,
and fundamental data for portfolio instruments.
"""

import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, List, Optional

from engine.providers.base import BaseEnrichmentProvider, ProviderError

logger = logging.getLogger(__name__)


@dataclass
class EnrichmentData:
    """Enrichment data for a ticker."""

    ticker: str
    name: Optional[str] = None
    sector: Optional[str] = None
    industry: Optional[str] = None
    market_cap: Optional[float] = None
    is_etf: bool = False
    holdings: Optional[Dict[str, float]] = None
    sector_breakdown: Optional[Dict[str, float]] = None
    description: Optional[str] = None
    currency: str = "USD"
    exchange: Optional[str] = None


class YFinanceEnrichmentProvider(BaseEnrichmentProvider):
    """Enrichment provider using Yahoo Finance."""

    # Known ETF tickers for quick identification
    KNOWN_ETFS = {
        "SPY", "IVV", "VOO", "VTI", "QQQ", "DIA", "IWM", "IJR", "VB",
        "EFA", "VEA", "IEFA", "VWO", "IEMG", "EEM",
        "TLT", "IEF", "SHY", "AGG", "BND", "LQD", "HYG", "TIP",
        "GLD", "IAU", "SLV", "USO", "DBC",
        "VNQ", "IYR", "XLRE",
        "XLE", "XLF", "XLK", "XLV", "XLY", "XLP", "XLI", "XLU", "XLB", "XLC",
        "VDE", "VFH", "VGT", "VHT", "VCR", "VDC", "VIS", "VPU", "VAW", "VOX",
        "SMH", "IBB", "KRE", "OIH", "SCHA",
    }

    # Sector mapping for standardization
    SECTOR_MAP = {
        "Technology": "technology",
        "Information Technology": "technology",
        "Healthcare": "healthcare",
        "Health Care": "healthcare",
        "Financial Services": "financials",
        "Financials": "financials",
        "Consumer Cyclical": "consumer_discretionary",
        "Consumer Discretionary": "consumer_discretionary",
        "Consumer Defensive": "consumer_staples",
        "Consumer Staples": "consumer_staples",
        "Industrials": "industrials",
        "Energy": "energy",
        "Utilities": "utilities",
        "Real Estate": "real_estate",
        "Materials": "materials",
        "Basic Materials": "materials",
        "Communication Services": "communication_services",
        "Telecommunication Services": "communication_services",
    }

    def __init__(self, cache_size: int = 256):
        """Initialize provider.

        Args:
            cache_size: LRU cache size for ticker info
        """
        self._cache_size = cache_size

    @property
    def name(self) -> str:
        return "yfinance"

    @lru_cache(maxsize=256)
    def get_info(self, ticker: str) -> Dict[str, Any]:
        """Get general information for a ticker.

        Args:
            ticker: Ticker symbol

        Returns:
            Dictionary with ticker information
        """
        import yfinance as yf

        try:
            yf_ticker = yf.Ticker(ticker)
            info = yf_ticker.info

            return {
                "ticker": ticker,
                "name": info.get("longName") or info.get("shortName"),
                "sector": info.get("sector"),
                "industry": info.get("industry"),
                "market_cap": info.get("marketCap"),
                "is_etf": info.get("quoteType") == "ETF" or ticker in self.KNOWN_ETFS,
                "currency": info.get("currency", "USD"),
                "exchange": info.get("exchange"),
                "description": info.get("longBusinessSummary"),
                "beta": info.get("beta"),
                "dividend_yield": info.get("dividendYield"),
                "pe_ratio": info.get("trailingPE"),
                "pb_ratio": info.get("priceToBook"),
            }

        except Exception as e:
            logger.warning(f"Failed to get info for {ticker}: {e}")
            return {"ticker": ticker, "is_etf": ticker in self.KNOWN_ETFS}

    def get_sector(self, ticker: str) -> Optional[str]:
        """Get standardized sector for a ticker."""
        info = self.get_info(ticker)
        raw_sector = info.get("sector")

        if raw_sector:
            return self.SECTOR_MAP.get(raw_sector, raw_sector.lower())

        return None

    def get_industry(self, ticker: str) -> Optional[str]:
        """Get industry for a ticker."""
        info = self.get_info(ticker)
        return info.get("industry")

    def get_holdings(self, ticker: str) -> Optional[Dict[str, float]]:
        """Get ETF holdings.

        Args:
            ticker: ETF ticker symbol

        Returns:
            Dictionary mapping holding ticker to weight (0-1), or None
        """
        import yfinance as yf

        info = self.get_info(ticker)
        if not info.get("is_etf"):
            return None

        try:
            yf_ticker = yf.Ticker(ticker)

            # Try to get holdings from yfinance
            try:
                holdings_df = yf_ticker.get_holdings()
                if holdings_df is not None and not holdings_df.empty:
                    holdings = {}
                    for _, row in holdings_df.iterrows():
                        symbol = row.get("Symbol") or row.get("symbol")
                        weight = row.get("Holding Percent") or row.get("% Assets", 0)
                        if symbol and weight:
                            # Convert percentage to decimal
                            if weight > 1:
                                weight = weight / 100
                            holdings[symbol] = weight
                    return holdings if holdings else None
            except Exception:
                pass

            # Fallback: try institutional holders
            try:
                holders = yf_ticker.institutional_holders
                if holders is not None and not holders.empty:
                    # This gives holders, not holdings, so less useful
                    pass
            except Exception:
                pass

            return None

        except Exception as e:
            logger.warning(f"Failed to get holdings for {ticker}: {e}")
            return None

    def get_sector_breakdown(self, ticker: str) -> Optional[Dict[str, float]]:
        """Get sector breakdown for an ETF.

        Args:
            ticker: ETF ticker symbol

        Returns:
            Dictionary mapping sector to weight (0-1), or None
        """
        info = self.get_info(ticker)
        if not info.get("is_etf"):
            return None

        # For sector ETFs, return 100% in that sector
        sector_etf_map = {
            "XLE": {"energy": 1.0},
            "XLF": {"financials": 1.0},
            "XLK": {"technology": 1.0},
            "XLV": {"healthcare": 1.0},
            "XLY": {"consumer_discretionary": 1.0},
            "XLP": {"consumer_staples": 1.0},
            "XLI": {"industrials": 1.0},
            "XLU": {"utilities": 1.0},
            "XLB": {"materials": 1.0},
            "XLC": {"communication_services": 1.0},
            "XLRE": {"real_estate": 1.0},
            "VNQ": {"real_estate": 1.0},
        }

        if ticker in sector_etf_map:
            return sector_etf_map[ticker]

        # For broad ETFs, estimate from holdings
        holdings = self.get_holdings(ticker)
        if not holdings:
            return None

        sector_weights: Dict[str, float] = {}
        total_mapped = 0.0

        for holding_ticker, weight in holdings.items():
            sector = self.get_sector(holding_ticker)
            if sector:
                sector_weights[sector] = sector_weights.get(sector, 0) + weight
                total_mapped += weight

        # Normalize if we only mapped partial holdings
        if sector_weights and total_mapped > 0:
            factor = 1.0 / total_mapped
            return {k: v * factor for k, v in sector_weights.items()}

        return None

    def get_enrichment(self, ticker: str) -> EnrichmentData:
        """Get complete enrichment data for a ticker.

        Args:
            ticker: Ticker symbol

        Returns:
            EnrichmentData object
        """
        info = self.get_info(ticker)

        return EnrichmentData(
            ticker=ticker,
            name=info.get("name"),
            sector=self.get_sector(ticker),
            industry=info.get("industry"),
            market_cap=info.get("market_cap"),
            is_etf=info.get("is_etf", False),
            holdings=self.get_holdings(ticker) if info.get("is_etf") else None,
            sector_breakdown=self.get_sector_breakdown(ticker) if info.get("is_etf") else None,
            description=info.get("description"),
            currency=info.get("currency", "USD"),
            exchange=info.get("exchange"),
        )

    def get_batch_enrichment(self, tickers: List[str]) -> Dict[str, EnrichmentData]:
        """Get enrichment data for multiple tickers.

        Args:
            tickers: List of ticker symbols

        Returns:
            Dictionary mapping ticker to EnrichmentData
        """
        return {ticker: self.get_enrichment(ticker) for ticker in tickers}

    def is_etf(self, ticker: str) -> bool:
        """Check if ticker is an ETF."""
        if ticker in self.KNOWN_ETFS:
            return True

        info = self.get_info(ticker)
        return info.get("is_etf", False)

    def classify_universe(
        self, tickers: List[str]
    ) -> Dict[str, List[str]]:
        """Classify tickers into categories.

        Args:
            tickers: List of ticker symbols

        Returns:
            Dictionary with categories as keys and lists of tickers
        """
        classification = {
            "etfs": [],
            "equities": [],
            "by_sector": {},
        }

        for ticker in tickers:
            info = self.get_info(ticker)

            if info.get("is_etf"):
                classification["etfs"].append(ticker)
            else:
                classification["equities"].append(ticker)

            sector = self.get_sector(ticker)
            if sector:
                if sector not in classification["by_sector"]:
                    classification["by_sector"][sector] = []
                classification["by_sector"][sector].append(ticker)

        return classification
