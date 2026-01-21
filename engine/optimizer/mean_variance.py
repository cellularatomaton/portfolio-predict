"""
Mean-variance portfolio optimizer for Portfolio Predict.

Implements Markowitz mean-variance optimization with transaction costs
and comprehensive constraint handling using cvxpy.
"""

from typing import Any, Dict, List, Optional

import cvxpy as cp
import numpy as np

from engine.optimizer.base import BaseOptimizer, OptimizationResult
from engine.optimizer.constraints import (
    PortfolioConstraints,
    build_constraints,
    check_constraints_satisfied,
)


class MeanVarianceOptimizer(BaseOptimizer):
    """Mean-variance portfolio optimizer.

    Solves:
        max  w'μ - λ w'Σw - c ||w - w_prev||_1
        s.t. constraints
    """

    def __init__(
        self,
        risk_aversion: float = 2.5,
        risk_free_rate: float = 0.05,
        transaction_cost: float = 0.001,
        solver: str = "ECOS",
        solver_options: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ):
        """Initialize mean-variance optimizer.

        Args:
            risk_aversion: Risk aversion parameter (lambda)
            risk_free_rate: Annual risk-free rate
            transaction_cost: Transaction cost coefficient
            solver: CVXPY solver to use (ECOS, SCS, OSQP)
            solver_options: Additional solver options
            **kwargs: Additional parameters
        """
        super().__init__(
            risk_aversion=risk_aversion,
            risk_free_rate=risk_free_rate,
            transaction_cost=transaction_cost,
            **kwargs,
        )
        self.solver = solver
        self.solver_options = solver_options or {}

    @property
    def name(self) -> str:
        return "mean_variance"

    def optimize(
        self,
        mu: np.ndarray,
        cov: np.ndarray,
        tickers: List[str],
        constraints: Optional[PortfolioConstraints] = None,
        prev_weights: Optional[np.ndarray] = None,
        sector_map: Optional[Dict[str, str]] = None,
    ) -> OptimizationResult:
        """Optimize portfolio using mean-variance framework.

        Args:
            mu: Expected returns vector (annualized)
            cov: Covariance matrix (annualized)
            tickers: Ticker symbols
            constraints: Portfolio constraints
            prev_weights: Previous weights for turnover cost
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

        # Build constraint matrices
        constraint_data = build_constraints(
            constraints, n, tickers, sector_map, prev_weights
        )

        # Define optimization variable
        w = cp.Variable(n)

        # Objective: maximize return - risk_aversion * variance - transaction_costs
        portfolio_return = mu @ w
        portfolio_variance = cp.quad_form(w, cov)

        objective = portfolio_return - self.risk_aversion * portfolio_variance

        # Add transaction cost term if we have previous weights
        if prev_weights is not None and self.transaction_cost > 0:
            turnover_penalty = self.transaction_cost * cp.norm(w - prev_weights, 1)
            objective = objective - turnover_penalty

        # Build constraints list
        cvxpy_constraints = []

        # Bounds
        for i, (lower, upper) in enumerate(constraint_data["bounds"]):
            cvxpy_constraints.append(w[i] >= lower)
            cvxpy_constraints.append(w[i] <= upper)

        # Equality constraints
        for A, b in constraint_data["equality"]:
            cvxpy_constraints.append(A @ w == b)

        # Inequality constraints
        for G, h in constraint_data["inequality"]:
            cvxpy_constraints.append(G @ w <= h)

        # Turnover constraint (if specified as hard constraint)
        if "turnover" in constraint_data:
            tc_data = constraint_data["turnover"]
            if prev_weights is not None:
                cvxpy_constraints.append(
                    cp.norm(w - tc_data["prev_weights"], 1) <= 2 * tc_data["max_turnover"]
                )

        # Solve
        problem = cp.Problem(cp.Maximize(objective), cvxpy_constraints)

        try:
            # Try primary solver
            problem.solve(solver=getattr(cp, self.solver), **self.solver_options)
        except Exception:
            # Fall back to SCS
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
            return OptimizationResult(
                weights=np.zeros(n),
                tickers=tickers,
                expected_return=0,
                expected_volatility=0,
                sharpe_ratio=0,
                success=False,
                solver_status=problem.status,
            )

        # Extract weights
        weights = np.array(w.value).flatten()

        # Clean up very small weights
        weights[np.abs(weights) < 1e-8] = 0

        # Renormalize if fully invested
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
            iterations=problem.solver_stats.num_iters if hasattr(problem, 'solver_stats') else None,
            constraints_satisfied=constraints_satisfied,
        )

    def efficient_frontier(
        self,
        mu: np.ndarray,
        cov: np.ndarray,
        tickers: List[str],
        constraints: Optional[PortfolioConstraints] = None,
        n_points: int = 20,
        sector_map: Optional[Dict[str, str]] = None,
    ) -> List[OptimizationResult]:
        """Generate efficient frontier by varying risk aversion.

        Args:
            mu: Expected returns
            cov: Covariance matrix
            tickers: Ticker symbols
            constraints: Portfolio constraints
            n_points: Number of points on frontier
            sector_map: Ticker to sector mapping

        Returns:
            List of OptimizationResults along frontier
        """
        # Range of risk aversion values
        lambdas = np.logspace(-1, 2, n_points)

        results = []
        original_lambda = self.risk_aversion

        for lam in lambdas:
            self.risk_aversion = lam
            result = self.optimize(mu, cov, tickers, constraints, sector_map=sector_map)
            if result.success:
                results.append(result)

        self.risk_aversion = original_lambda

        # Sort by expected return
        results.sort(key=lambda x: x.expected_return)

        return results

    def minimum_variance(
        self,
        cov: np.ndarray,
        tickers: List[str],
        constraints: Optional[PortfolioConstraints] = None,
        sector_map: Optional[Dict[str, str]] = None,
    ) -> OptimizationResult:
        """Find minimum variance portfolio.

        Args:
            cov: Covariance matrix
            tickers: Ticker symbols
            constraints: Portfolio constraints
            sector_map: Ticker to sector mapping

        Returns:
            OptimizationResult for min-var portfolio
        """
        # Use zero expected returns (only minimize variance)
        mu = np.zeros(len(tickers))

        # Very high risk aversion
        original_lambda = self.risk_aversion
        self.risk_aversion = 1000

        result = self.optimize(mu, cov, tickers, constraints, sector_map=sector_map)

        self.risk_aversion = original_lambda

        return result
