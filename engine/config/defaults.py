"""
Auto-estimation logic for configuration defaults.

Provides intelligent defaults based on universe size, available data,
and common best practices for portfolio optimization.
"""

from datetime import date, timedelta
from typing import Any, Dict, List, Optional

from engine.config.schema import (
    Config,
    ConstraintsConfig,
    ModelConfig,
    OptimizerConfig,
    PolymarketConfig,
    ProvidersConfig,
    RebalanceCadence,
    RebalancingConfig,
    StorageConfig,
    UniverseConfig,
)


def estimate_defaults(
    tickers: List[str],
    sectors: Optional[Dict[str, List[str]]] = None,
    lookback_years: int = 3,
) -> Config:
    """Estimate sensible default configuration based on universe.

    Args:
        tickers: List of ticker symbols
        sectors: Optional sector groupings
        lookback_years: Years of historical data to use

    Returns:
        Config with estimated defaults
    """
    n_assets = len(tickers)

    # Estimate max weight based on universe size
    # Smaller universe -> more concentration allowed
    if n_assets <= 5:
        max_weight = 0.40
    elif n_assets <= 10:
        max_weight = 0.25
    elif n_assets <= 20:
        max_weight = 0.15
    else:
        max_weight = 0.10

    # Estimate risk aversion
    # More assets -> lower risk aversion (more diversification available)
    risk_aversion = max(1.0, 5.0 - (n_assets * 0.1))

    # Auto-detect sectors if not provided
    if sectors is None:
        sectors = _auto_detect_sectors(tickers)

    # Calculate sector caps
    sector_caps = {}
    for sector_name, sector_tickers in sectors.items():
        # Allow up to 40% per sector, but at least enough for equal weight
        min_cap = len(sector_tickers) / n_assets if n_assets > 0 else 0.2
        sector_caps[sector_name] = max(0.40, min_cap + 0.10)

    # Estimate training window
    # More assets need more data for stable covariance
    min_train_days = max(252, n_assets * 20)

    # Calculate start date
    start_date = date.today() - timedelta(days=lookback_years * 365)

    return Config(
        universe=UniverseConfig(
            tickers=tickers,
            sectors=sectors,
            benchmark="SPY" if "SPY" in tickers else tickers[0] if tickers else None,
        ),
        polymarket=PolymarketConfig(
            auto_mapping={"enabled": True, "min_confidence": 0.7},
        ),
        rebalancing=RebalancingConfig(
            cadence=RebalanceCadence.WEEKLY,
            day_of_week=4,  # Friday
        ),
        model=ModelConfig(
            type="ridge",
            horizon=60,
            min_train_days=min(min_train_days, 504),  # Cap at 2 years
        ),
        optimizer=OptimizerConfig(
            type="mean_variance",
            risk_aversion=risk_aversion,
            constraints=ConstraintsConfig(
                max_weight=max_weight,
                long_only=True,
                sector_caps=sector_caps,
            ),
        ),
        providers=ProvidersConfig(),
        storage=StorageConfig(),
        start_date=start_date,
    )


def get_default_config() -> Config:
    """Get a minimal default configuration.

    Returns:
        Config with minimal defaults (no tickers)
    """
    return Config()


def _auto_detect_sectors(tickers: List[str]) -> Dict[str, List[str]]:
    """Auto-detect sector groupings based on common ticker patterns.

    Args:
        tickers: List of ticker symbols

    Returns:
        Dictionary mapping sector names to tickers
    """
    # Common sector ETF patterns
    sector_patterns = {
        "equity_us_large": ["SPY", "IVV", "VOO", "VTI", "QQQ", "DIA"],
        "equity_us_small": ["IWM", "IJR", "VB", "SCHA"],
        "equity_intl": ["EFA", "VEA", "IEFA", "VWO", "IEMG", "EEM"],
        "fixed_income": ["TLT", "IEF", "SHY", "AGG", "BND", "LQD", "HYG", "TIP"],
        "alternatives": ["GLD", "IAU", "SLV", "USO", "DBC", "VNQ", "IYR", "REIT"],
        "sectors_energy": ["XLE", "VDE", "OIH"],
        "sectors_financials": ["XLF", "VFH", "KRE"],
        "sectors_technology": ["XLK", "VGT", "SMH"],
        "sectors_healthcare": ["XLV", "VHT", "IBB"],
        "sectors_consumer": ["XLY", "XLP", "VCR", "VDC"],
        "sectors_industrials": ["XLI", "VIS"],
        "sectors_utilities": ["XLU", "VPU"],
        "sectors_materials": ["XLB", "VAW"],
        "sectors_realestate": ["XLRE", "VNQ"],
        "sectors_communications": ["XLC", "VOX"],
    }

    # Reverse lookup: ticker -> sector
    ticker_to_sector: Dict[str, str] = {}
    for sector, sector_tickers in sector_patterns.items():
        for t in sector_tickers:
            ticker_to_sector[t] = sector

    # Group provided tickers by sector
    sectors: Dict[str, List[str]] = {}
    unclassified: List[str] = []

    for ticker in tickers:
        ticker_upper = ticker.upper()
        if ticker_upper in ticker_to_sector:
            sector = ticker_to_sector[ticker_upper]
            if sector not in sectors:
                sectors[sector] = []
            sectors[sector].append(ticker_upper)
        else:
            unclassified.append(ticker_upper)

    # Add unclassified as "other" if any
    if unclassified:
        sectors["other"] = unclassified

    return sectors


def estimate_risk_aversion(
    historical_returns: Optional[Any] = None,
    target_volatility: float = 0.15,
) -> float:
    """Estimate appropriate risk aversion parameter.

    Args:
        historical_returns: Historical return series (optional)
        target_volatility: Target portfolio volatility (annual)

    Returns:
        Estimated risk aversion parameter
    """
    # If no historical data, use rule of thumb
    # lambda = 1 / (2 * target_vol^2)
    # For 15% vol -> lambda ~ 22
    # But we cap it to reasonable range

    base_lambda = 1.0 / (2 * target_volatility**2)
    return min(max(base_lambda, 0.5), 10.0)


def estimate_rebalance_cadence(
    transaction_cost: float = 0.001,
    expected_turnover: float = 0.3,
) -> RebalanceCadence:
    """Estimate appropriate rebalancing frequency.

    Based on transaction costs and expected turnover.

    Args:
        transaction_cost: Cost per unit traded (one-way)
        expected_turnover: Expected turnover per rebalance

    Returns:
        Recommended rebalancing cadence
    """
    # Annual cost = frequency * turnover * cost * 2 (round trip)
    # Try to keep annual cost under 1%

    annual_cost_weekly = 52 * expected_turnover * transaction_cost * 2
    annual_cost_monthly = 12 * expected_turnover * transaction_cost * 2

    if annual_cost_weekly < 0.01:
        return RebalanceCadence.WEEKLY
    elif annual_cost_monthly < 0.01:
        return RebalanceCadence.MONTHLY
    else:
        return RebalanceCadence.QUARTERLY
