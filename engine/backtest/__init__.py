"""
Backtesting module for Portfolio Predict.

Provides walk-forward backtesting framework and performance metrics
for evaluating prediction models and portfolio strategies.
"""

from engine.backtest.walk_forward import (
    WalkForwardBacktest,
    BacktestConfig,
    BacktestResult,
)
from engine.backtest.metrics import (
    compute_returns_metrics,
    compute_model_metrics,
    compute_portfolio_metrics,
    PerformanceReport,
)

__all__ = [
    "WalkForwardBacktest",
    "BacktestConfig",
    "BacktestResult",
    "compute_returns_metrics",
    "compute_model_metrics",
    "compute_portfolio_metrics",
    "PerformanceReport",
]
