"""
Auto-calibration for Portfolio Predict optimizers.

Provides grid search and validation-based calibration for
risk aversion and transaction cost parameters.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from engine.optimizer.base import OptimizationResult
from engine.optimizer.constraints import PortfolioConstraints
from engine.optimizer.mean_variance import MeanVarianceOptimizer
from engine.optimizer.risk_models import RiskModel, LedoitWolfRiskModel


@dataclass
class CalibrationResult:
    """Result of optimizer calibration."""

    best_risk_aversion: float
    best_transaction_cost: float
    best_sharpe: float
    avg_turnover: float
    grid_results: pd.DataFrame
    n_periods: int


class AutoCalibrator:
    """Calibrate optimizer parameters using walk-forward validation."""

    def __init__(
        self,
        risk_aversion_grid: Optional[List[float]] = None,
        transaction_cost_grid: Optional[List[float]] = None,
        target_turnover: Optional[float] = None,
        min_sharpe_improvement: float = 0.05,
    ):
        """Initialize auto-calibrator.

        Args:
            risk_aversion_grid: Grid of risk aversion values to try
            transaction_cost_grid: Grid of transaction cost values
            target_turnover: Target average turnover (if specified)
            min_sharpe_improvement: Minimum improvement to justify higher TC
        """
        self.risk_aversion_grid = risk_aversion_grid or [
            0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0
        ]
        self.transaction_cost_grid = transaction_cost_grid or [
            0.0, 0.0005, 0.001, 0.002, 0.005, 0.01
        ]
        self.target_turnover = target_turnover
        self.min_sharpe_improvement = min_sharpe_improvement

    def calibrate(
        self,
        returns: pd.DataFrame,
        expected_returns: pd.DataFrame,
        risk_model: Optional[RiskModel] = None,
        constraints: Optional[PortfolioConstraints] = None,
        validation_periods: int = 12,
        estimation_window: int = 252,
    ) -> CalibrationResult:
        """Calibrate optimizer parameters.

        Args:
            returns: Historical returns DataFrame (dates x tickers)
            expected_returns: Expected returns DataFrame (dates x tickers)
            risk_model: Risk model for covariance estimation
            constraints: Portfolio constraints
            validation_periods: Number of validation periods
            estimation_window: Window for covariance estimation

        Returns:
            CalibrationResult with optimal parameters
        """
        risk_model = risk_model or LedoitWolfRiskModel()
        constraints = constraints or PortfolioConstraints()
        tickers = list(returns.columns)

        # Generate validation periods
        dates = sorted(returns.index)
        period_length = len(dates) // validation_periods

        results = []

        for lambda_val in self.risk_aversion_grid:
            for tc_val in self.transaction_cost_grid:
                optimizer = MeanVarianceOptimizer(
                    risk_aversion=lambda_val,
                    transaction_cost=tc_val,
                )

                period_returns = []
                period_turnovers = []
                prev_weights = None

                for i in range(validation_periods):
                    start_idx = i * period_length
                    end_idx = min((i + 1) * period_length, len(dates) - 1)

                    if start_idx < estimation_window:
                        continue

                    # Estimate covariance using historical data
                    est_start = max(0, start_idx - estimation_window)
                    est_returns = returns.iloc[est_start:start_idx]
                    cov = risk_model.estimate(est_returns)

                    # Get expected returns for this period
                    if dates[start_idx] in expected_returns.index:
                        mu = expected_returns.loc[dates[start_idx]].values
                    else:
                        # Use historical mean as fallback
                        mu = est_returns.mean().values * 252

                    # Optimize
                    result = optimizer.optimize(
                        mu=mu,
                        cov=cov,
                        tickers=tickers,
                        constraints=constraints,
                        prev_weights=prev_weights,
                    )

                    if not result.success:
                        continue

                    # Calculate realized return for this period
                    period_data = returns.iloc[start_idx:end_idx]
                    daily_returns = (period_data * result.weights).sum(axis=1)
                    period_return = (1 + daily_returns).prod() - 1

                    period_returns.append(period_return)
                    if result.turnover is not None:
                        period_turnovers.append(result.turnover)

                    prev_weights = result.weights

                if len(period_returns) < 3:
                    continue

                # Calculate metrics
                avg_return = np.mean(period_returns)
                vol = np.std(period_returns) * np.sqrt(validation_periods)
                sharpe = avg_return / vol if vol > 0 else 0
                avg_turnover = np.mean(period_turnovers) if period_turnovers else 0

                results.append({
                    "risk_aversion": lambda_val,
                    "transaction_cost": tc_val,
                    "avg_return": avg_return,
                    "volatility": vol,
                    "sharpe": sharpe,
                    "avg_turnover": avg_turnover,
                    "n_periods": len(period_returns),
                })

        if not results:
            # Return defaults
            return CalibrationResult(
                best_risk_aversion=2.5,
                best_transaction_cost=0.001,
                best_sharpe=0,
                avg_turnover=0,
                grid_results=pd.DataFrame(),
                n_periods=0,
            )

        results_df = pd.DataFrame(results)

        # Find best parameters
        if self.target_turnover is not None:
            # Filter to results meeting turnover target
            feasible = results_df[
                results_df["avg_turnover"] <= self.target_turnover * 1.2
            ]
            if feasible.empty:
                feasible = results_df
        else:
            feasible = results_df

        best_idx = feasible["sharpe"].idxmax()
        best = feasible.loc[best_idx]

        return CalibrationResult(
            best_risk_aversion=best["risk_aversion"],
            best_transaction_cost=best["transaction_cost"],
            best_sharpe=best["sharpe"],
            avg_turnover=best["avg_turnover"],
            grid_results=results_df,
            n_periods=int(best["n_periods"]),
        )


def calibrate_risk_aversion(
    historical_returns: pd.DataFrame,
    target_volatility: float = 0.15,
    target_sharpe: float = 0.5,
) -> float:
    """Simple risk aversion calibration from historical data.

    Args:
        historical_returns: Historical return series
        target_volatility: Target portfolio volatility
        target_sharpe: Target Sharpe ratio

    Returns:
        Calibrated risk aversion parameter
    """
    # Use inverse volatility scaling
    historical_vol = historical_returns.std().mean() * np.sqrt(252)

    if historical_vol <= 0:
        return 2.5  # Default

    # lambda = target_sharpe / (2 * target_vol^2)
    # This comes from first-order condition of mean-variance
    lambda_val = target_sharpe / (2 * target_volatility ** 2)

    # Scale by historical vol
    vol_ratio = historical_vol / target_volatility
    lambda_val = lambda_val * vol_ratio

    # Clamp to reasonable range
    return max(0.5, min(lambda_val, 20.0))


def estimate_transaction_cost(
    avg_spread: float = 0.0005,
    market_impact: float = 0.0002,
    commission: float = 0.0001,
) -> float:
    """Estimate total transaction cost coefficient.

    Args:
        avg_spread: Average bid-ask spread (half spread)
        market_impact: Market impact coefficient
        commission: Broker commission

    Returns:
        Total transaction cost per unit traded
    """
    return avg_spread + market_impact + commission


def sensitivity_analysis(
    optimizer: MeanVarianceOptimizer,
    mu: np.ndarray,
    cov: np.ndarray,
    tickers: List[str],
    constraints: PortfolioConstraints,
    param_name: str = "risk_aversion",
    param_range: Optional[List[float]] = None,
) -> pd.DataFrame:
    """Analyze sensitivity to a parameter.

    Args:
        optimizer: Optimizer instance
        mu: Expected returns
        cov: Covariance matrix
        tickers: Ticker symbols
        constraints: Portfolio constraints
        param_name: Parameter to vary
        param_range: Values to test

    Returns:
        DataFrame with sensitivity analysis results
    """
    if param_range is None:
        if param_name == "risk_aversion":
            param_range = [0.5, 1.0, 2.0, 3.0, 5.0, 10.0]
        elif param_name == "transaction_cost":
            param_range = [0, 0.001, 0.002, 0.005, 0.01]
        else:
            param_range = []

    results = []
    original_value = getattr(optimizer, param_name)

    for value in param_range:
        setattr(optimizer, param_name, value)
        result = optimizer.optimize(mu, cov, tickers, constraints)

        if result.success:
            results.append({
                param_name: value,
                "expected_return": result.expected_return,
                "expected_volatility": result.expected_volatility,
                "sharpe_ratio": result.sharpe_ratio,
                "concentration": result.concentration,
                "active_positions": result.active_positions,
            })

    setattr(optimizer, param_name, original_value)

    return pd.DataFrame(results)
