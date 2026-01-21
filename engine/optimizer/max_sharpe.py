"""
Maximum Sharpe ratio portfolio optimizer for Portfolio Predict.

Implements max-Sharpe optimization using Charnes-Cooper transformation
to convert the problem to a convex quadratic program.
"""

from typing import Any, Dict, List, Optional

import cvxpy as cp
import numpy as np

from engine.optimizer.base import BaseOptimizer, OptimizationResult
from engine.optimizer.constraints import (
    PortfolioConstraints,
    check_constraints_satisfied,
)


class MaxSharpeOptimizer(BaseOptimizer):
    """Maximum Sharpe ratio portfolio optimizer.

    Uses Charnes-Cooper transformation:
        min  y'Σy
        s.t. (μ - rf)'y = 1
             1'y = κ
             κ > 0, y >= 0 (for long-only)

    Solution: w* = y* / κ*
    """

    def __init__(
        self,
        risk_free_rate: float = 0.05,
        transaction_cost: float = 0.001,
        solver: str = "ECOS",
        solver_options: Optional[Dict[str, Any]] = None,
        min_expected_return: Optional[float] = None,
        **kwargs: Any,
    ):
        """Initialize max-Sharpe optimizer.

        Args:
            risk_free_rate: Annual risk-free rate
            transaction_cost: Transaction cost coefficient
            solver: CVXPY solver to use
            solver_options: Additional solver options
            min_expected_return: Minimum required expected return
            **kwargs: Additional parameters
        """
        super().__init__(
            risk_aversion=1.0,  # Not used for max-Sharpe
            risk_free_rate=risk_free_rate,
            transaction_cost=transaction_cost,
            **kwargs,
        )
        self.solver = solver
        self.solver_options = solver_options or {}
        self.min_expected_return = min_expected_return

    @property
    def name(self) -> str:
        return "max_sharpe"

    def optimize(
        self,
        mu: np.ndarray,
        cov: np.ndarray,
        tickers: List[str],
        constraints: Optional[PortfolioConstraints] = None,
        prev_weights: Optional[np.ndarray] = None,
        sector_map: Optional[Dict[str, str]] = None,
    ) -> OptimizationResult:
        """Optimize portfolio to maximize Sharpe ratio.

        Args:
            mu: Expected returns vector (annualized)
            cov: Covariance matrix (annualized)
            tickers: Ticker symbols
            constraints: Portfolio constraints
            prev_weights: Previous weights (for reporting, not in objective)
            sector_map: Ticker to sector mapping

        Returns:
            OptimizationResult with optimal weights
        """
        n = len(tickers)
        self._validate_inputs(mu, cov, tickers)

        # Default constraints if not provided
        if constraints is None:
            constraints = PortfolioConstraints()

        # Ensure PSD covariance
        cov = self._ensure_psd(cov)

        # Daily risk-free rate
        rf_daily = self.risk_free_rate / 252

        # Excess returns
        excess_mu = mu - rf_daily

        # Check if any positive excess returns exist
        if np.all(excess_mu <= 0):
            # All expected returns below risk-free rate
            # Return minimum variance portfolio
            return self._fallback_min_variance(cov, tickers, constraints, prev_weights, sector_map)

        # Charnes-Cooper transformation
        # Variables: y (n-dimensional), kappa (scalar)
        y = cp.Variable(n)
        kappa = cp.Variable(1)

        # Objective: minimize variance in transformed space
        objective = cp.quad_form(y, cov)

        # Constraints
        cvxpy_constraints = []

        # (μ - rf)'y = 1 (normalization for Charnes-Cooper)
        cvxpy_constraints.append(excess_mu @ y == 1)

        # 1'y = κ (sum to kappa for later normalization)
        cvxpy_constraints.append(cp.sum(y) == kappa)

        # κ > 0
        cvxpy_constraints.append(kappa >= 1e-6)

        # Long-only: y >= 0
        if constraints.long_only:
            cvxpy_constraints.append(y >= 0)

        # Max weight: y_i <= max_weight * κ
        if constraints.max_weight < 1:
            cvxpy_constraints.append(y <= constraints.max_weight * kappa)

        # Sector constraints (transformed)
        if sector_map and constraints.sector_caps:
            for sector, cap in constraints.sector_caps.items():
                sector_mask = np.array([
                    1.0 if sector_map.get(ticker) == sector else 0.0
                    for ticker in tickers
                ])
                if sector_mask.sum() > 0:
                    cvxpy_constraints.append(sector_mask @ y <= cap * kappa)

        # Solve
        problem = cp.Problem(cp.Minimize(objective), cvxpy_constraints)

        try:
            problem.solve(solver=getattr(cp, self.solver), **self.solver_options)
        except Exception:
            try:
                problem.solve(solver=cp.SCS, **self.solver_options)
            except Exception as e:
                return OptimizationResult(
                    weights=np.zeros(n),
                    tickers=tickers,
                    expected_return=0,
                    expected_volatility=0,
                    sharpe_ratio=0,
                    success=False,
                    solver_status=str(e),
                )

        # Check solution status
        if problem.status not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            # Fallback to mean-variance
            return self._fallback_mean_variance(mu, cov, tickers, constraints, prev_weights, sector_map)

        # Extract solution
        y_opt = np.array(y.value).flatten()
        kappa_opt = float(kappa.value)

        if kappa_opt <= 0:
            return self._fallback_mean_variance(mu, cov, tickers, constraints, prev_weights, sector_map)

        # Transform back to weights
        weights = y_opt / kappa_opt

        # Clean up
        weights[np.abs(weights) < 1e-8] = 0

        # Renormalize
        if constraints.fully_invested and abs(weights.sum() - 1) > 1e-6:
            weights = weights / weights.sum()

        # Compute diagnostics
        diagnostics = self._compute_diagnostics(weights, mu, cov, prev_weights)

        # Check constraint satisfaction
        constraints_satisfied = check_constraints_satisfied(
            weights, constraints, tickers, sector_map, prev_weights
        )

        return OptimizationResult(
            weights=weights,
            tickers=tickers,
            expected_return=diagnostics["expected_return"],
            expected_volatility=diagnostics["expected_volatility"],
            sharpe_ratio=diagnostics["sharpe_ratio"],
            turnover=diagnostics.get("turnover"),
            concentration=diagnostics["concentration"],
            active_positions=diagnostics["active_positions"],
            transaction_cost=diagnostics.get("transaction_cost"),
            success=True,
            solver_status=problem.status,
            constraints_satisfied=constraints_satisfied,
        )

    def _fallback_min_variance(
        self,
        cov: np.ndarray,
        tickers: List[str],
        constraints: PortfolioConstraints,
        prev_weights: Optional[np.ndarray],
        sector_map: Optional[Dict[str, str]],
    ) -> OptimizationResult:
        """Fallback to minimum variance when expected returns are negative.

        Args:
            cov: Covariance matrix
            tickers: Ticker symbols
            constraints: Portfolio constraints
            prev_weights: Previous weights
            sector_map: Sector mapping

        Returns:
            OptimizationResult for min-var portfolio
        """
        from engine.optimizer.mean_variance import MeanVarianceOptimizer

        mv_opt = MeanVarianceOptimizer(
            risk_aversion=1000,  # High risk aversion for min-var
            risk_free_rate=self.risk_free_rate,
            transaction_cost=self.transaction_cost,
        )

        return mv_opt.optimize(
            mu=np.zeros(len(tickers)),
            cov=cov,
            tickers=tickers,
            constraints=constraints,
            prev_weights=prev_weights,
            sector_map=sector_map,
        )

    def _fallback_mean_variance(
        self,
        mu: np.ndarray,
        cov: np.ndarray,
        tickers: List[str],
        constraints: PortfolioConstraints,
        prev_weights: Optional[np.ndarray],
        sector_map: Optional[Dict[str, str]],
    ) -> OptimizationResult:
        """Fallback to mean-variance optimization.

        Args:
            mu: Expected returns
            cov: Covariance matrix
            tickers: Ticker symbols
            constraints: Portfolio constraints
            prev_weights: Previous weights
            sector_map: Sector mapping

        Returns:
            OptimizationResult from mean-variance
        """
        from engine.optimizer.mean_variance import MeanVarianceOptimizer

        mv_opt = MeanVarianceOptimizer(
            risk_aversion=2.5,
            risk_free_rate=self.risk_free_rate,
            transaction_cost=self.transaction_cost,
        )

        return mv_opt.optimize(
            mu=mu,
            cov=cov,
            tickers=tickers,
            constraints=constraints,
            prev_weights=prev_weights,
            sector_map=sector_map,
        )

    def tangency_portfolio(
        self,
        mu: np.ndarray,
        cov: np.ndarray,
        tickers: List[str],
        constraints: Optional[PortfolioConstraints] = None,
    ) -> OptimizationResult:
        """Find the tangency portfolio (max Sharpe).

        This is the main optimization - just an alias for optimize().

        Args:
            mu: Expected returns
            cov: Covariance matrix
            tickers: Ticker symbols
            constraints: Portfolio constraints

        Returns:
            OptimizationResult for tangency portfolio
        """
        return self.optimize(mu, cov, tickers, constraints)
