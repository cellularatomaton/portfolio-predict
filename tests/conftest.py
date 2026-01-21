"""
Pytest fixtures for Portfolio Predict tests.
"""

from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_tickers() -> List[str]:
    """Sample ticker list."""
    return ["SPY", "QQQ", "IWM", "TLT", "GLD"]


@pytest.fixture
def sample_prices(sample_tickers: List[str]) -> pd.DataFrame:
    """Generate sample price data."""
    np.random.seed(42)

    dates = pd.date_range(start="2022-01-01", end="2023-12-31", freq="B")
    records = []

    for ticker in sample_tickers:
        # Generate random walk prices
        base_price = 100 + np.random.randn() * 20
        returns = np.random.randn(len(dates)) * 0.01
        prices = base_price * np.exp(np.cumsum(returns))

        for i, d in enumerate(dates):
            records.append({
                "ticker": ticker,
                "date": d.date(),
                "open": prices[i] * (1 + np.random.randn() * 0.001),
                "high": prices[i] * (1 + abs(np.random.randn() * 0.01)),
                "low": prices[i] * (1 - abs(np.random.randn() * 0.01)),
                "close": prices[i],
                "adj_close": prices[i],
                "volume": int(abs(np.random.randn() * 1000000)),
            })

    return pd.DataFrame(records)


@pytest.fixture
def sample_returns(sample_prices: pd.DataFrame) -> pd.DataFrame:
    """Compute returns from prices."""
    pivot = sample_prices.pivot(index="date", columns="ticker", values="adj_close")
    returns = pivot.pct_change().dropna()
    return returns


@pytest.fixture
def sample_features(sample_prices: pd.DataFrame) -> pd.DataFrame:
    """Generate sample features."""
    tickers = sample_prices["ticker"].unique()
    dates = sample_prices["date"].unique()[252:]  # Skip first year for feature lookback

    records = []
    np.random.seed(42)

    for d in dates:
        for ticker in tickers:
            records.append({
                "date": d,
                "ticker": ticker,
                "inst_momentum_1m": np.random.randn() * 0.1,
                "inst_momentum_3m": np.random.randn() * 0.15,
                "inst_vol_21d": 0.15 + abs(np.random.randn() * 0.05),
                "inst_rsi": 50 + np.random.randn() * 15,
            })

    return pd.DataFrame(records)


@pytest.fixture
def sample_targets(sample_prices: pd.DataFrame) -> pd.DataFrame:
    """Generate sample targets (forward returns)."""
    tickers = sample_prices["ticker"].unique()
    dates = sample_prices["date"].unique()[:-60]  # Leave room for forward returns

    records = []
    np.random.seed(42)

    for d in dates[252:]:  # Skip first year
        for ticker in tickers:
            records.append({
                "date": d,
                "ticker": ticker,
                "target": np.random.randn() * 0.1,
            })

    return pd.DataFrame(records)


@pytest.fixture
def sample_cov(sample_tickers: List[str]) -> np.ndarray:
    """Generate sample covariance matrix."""
    n = len(sample_tickers)
    np.random.seed(42)

    # Generate random correlation matrix
    A = np.random.randn(n, n)
    corr = A @ A.T
    d = np.sqrt(np.diag(corr))
    corr = corr / np.outer(d, d)

    # Convert to covariance with 15-20% vol
    vols = 0.15 + np.random.rand(n) * 0.05
    cov = corr * np.outer(vols, vols)

    return cov


@pytest.fixture
def sample_mu(sample_tickers: List[str]) -> np.ndarray:
    """Generate sample expected returns."""
    np.random.seed(42)
    n = len(sample_tickers)
    return np.random.randn(n) * 0.05 + 0.08  # ~8% average return


@pytest.fixture
def temp_project(tmp_path: Path) -> Path:
    """Create temporary project structure."""
    project = tmp_path / "test_project"
    project.mkdir()

    (project / "data").mkdir()
    (project / "runs").mkdir()
    (project / "models").mkdir()
    (project / "reports").mkdir()

    # Create minimal config
    config_content = """
universe:
  tickers: [SPY, QQQ, IWM, TLT, GLD]
  sectors:
    equity: [SPY, QQQ, IWM]
    bonds: [TLT]
    alternatives: [GLD]

rebalancing:
  cadence: weekly

model:
  type: ridge
  horizon: 60

optimizer:
  type: mean_variance
  risk_aversion: 2.5
  constraints:
    max_weight: 0.25
    long_only: true
"""
    (project / "portfolio.yaml").write_text(config_content)

    return project


@pytest.fixture
def sample_config_dict() -> Dict:
    """Sample configuration dictionary."""
    return {
        "universe": {
            "tickers": ["SPY", "QQQ", "IWM", "TLT", "GLD"],
            "sectors": {
                "equity": ["SPY", "QQQ", "IWM"],
                "bonds": ["TLT"],
                "alternatives": ["GLD"],
            },
        },
        "rebalancing": {
            "cadence": "weekly",
            "day_of_week": 4,
        },
        "model": {
            "type": "ridge",
            "horizon": 60,
            "min_train_days": 252,
        },
        "optimizer": {
            "type": "mean_variance",
            "risk_aversion": 2.5,
            "transaction_cost": 0.001,
            "constraints": {
                "max_weight": 0.25,
                "long_only": True,
            },
        },
    }


@pytest.fixture
def sample_polymarket_data() -> pd.DataFrame:
    """Generate sample Polymarket data."""
    np.random.seed(42)

    market_ids = ["fed-rate-cut", "inflation-above-3", "recession-2024"]
    dates = pd.date_range(start="2023-01-01", end="2023-12-31", freq="D")

    records = []
    for market_id in market_ids:
        base_prob = 0.5 + np.random.randn() * 0.1
        for d in dates:
            prob = np.clip(base_prob + np.random.randn() * 0.02, 0.01, 0.99)
            base_prob = prob

            records.append({
                "market_id": market_id,
                "timestamp": pd.Timestamp(d),
                "outcome": "YES",
                "price": prob,
                "volume": abs(np.random.randn() * 10000),
            })

    return pd.DataFrame(records)
