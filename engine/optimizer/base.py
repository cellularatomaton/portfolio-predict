"""
Base optimizer interface for Portfolio Predict.

Defines abstract base class and result structures for portfolio optimizers.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass
class OptimizationResult:
    """Result of portfolio optimization."""

    weights: np.ndarray
    tickers: List[str]
    expected_return: float
    expected_volatility: float
    sharpe_ratio: float

    # Diagnostics
    turnover: Optional[float] = None
    concentration: Optional[float] = None  # HHI
    active_positions: Optional[int] = None
    transaction_cost: Optional[float] = None

    # Optimization info
    success: bool = True
    solver_status: Optional[str] = None
    iterations: Optional[int] = None

    # Constraints info
    constraints_satisfied: Dict[str, bool] = field(default_factory=dict)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert weights to DataFrame."""
        return pd.DataFrame({
            "ticker": self.tickers,
            "weight": self.weights,
        })

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "weights": dict(zip(self.tickers, self.weights.tolist())),
            "expected_return": self.expected_return,
            "expected_volatility": self.expected_volatility,
            "sharpe_ratio": self.sharpe_ratio,
            "turnover": self.turnover,
            "concentration": self.concentration,
            "active_positions": self.active_positions,
            "transaction_cost": self.transaction_cost,
            "success": self.success,
            "solver_status": self.solver_status,
            "constraints_satisfied": self.constraints_satisfied,
        }

    @property
    def effective_n(self) -> float:
        """Effective number of holdings (1/HHI)."""
        if self.concentration and self.concentration > 0:
            return 1.0 / self.concentration
        return len([w for w in self.weights if w > 1e-6])


class BaseOptimizer(ABC):
    """Abstract base class for portfolio optimizers."""

    def __init__(
        self,
        risk_aversion: float = 2.5,
        risk_free_rate: float = 0.05,
        transaction_cost: float = 0.001,
        **kwargs: Any,
    ):
        """Initialize optimizer.

        Args:
            risk_aversion: Risk aversion parameter (lambda)
            risk_free_rate: Annual risk-free rate
            transaction_cost: Transaction cost coefficient
            **kwargs: Additional parameters
        """
        self.risk_aversion = risk_aversion
        self.risk_free_rate = risk_free_rate
        self.transaction_cost = transaction_cost
        self.params = kwargs

    @property
    @abstractmethod
    def name(self) -> str:
        """Optimizer name."""
        ...

    @abstractmethod
    def optimize(
        self,
        mu: np.ndarray,
        cov: np.ndarray,
        tickers: List[str],
        constraints: Optional["PortfolioConstraints"] = None,
        prev_weights: Optional[np.ndarray] = None,
    ) -> OptimizationResult:
        """Optimize portfolio weights.

        Args:
            mu: Expected returns vector
            cov: Covariance matrix
            tickers: Ticker symbols
            constraints: Portfolio constraints
            prev_weights: Previous weights (for turnover penalty)

        Returns:
            OptimizationResult with optimal weights
        """
        ...

    def _compute_diagnostics(
        self,
        weights: np.ndarray,
        mu: np.ndarray,
        cov: np.ndarray,
        prev_weights: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Compute portfolio diagnostics.

        Args:
            weights: Portfolio weights
            mu: Expected returns
            cov: Covariance matrix
            prev_weights: Previous weights

        Returns:
            Dictionary of diagnostics
        """
        # Expected return (annualized)
        exp_return = float(np.dot(weights, mu))

        # Expected volatility (annualized)
        exp_vol = float(np.sqrt(np.dot(weights, np.dot(cov, weights))))

        # Sharpe ratio
        daily_rf = self.risk_free_rate / 252
        sharpe = (exp_return - daily_rf) / exp_vol if exp_vol > 0 else 0

        # Concentration (HHI)
        concentration = float(np.sum(weights ** 2))

        # Active positions
        active_positions = int(np.sum(weights > 1e-6))

        # Turnover
        if prev_weights is not None:
            turnover = float(np.sum(np.abs(weights - prev_weights)) / 2)
            tc = turnover * self.transaction_cost
        else:
            turnover = None
            tc = None

        return {
            "expected_return": exp_return,
            "expected_volatility": exp_vol,
            "sharpe_ratio": sharpe,
            "concentration": concentration,
            "active_positions": active_positions,
            "turnover": turnover,
            "transaction_cost": tc,
        }

    def _validate_inputs(
        self,
        mu: np.ndarray,
        cov: np.ndarray,
        tickers: List[str],
    ) -> None:
        """Validate optimization inputs.

        Args:
            mu: Expected returns vector
            cov: Covariance matrix
            tickers: Ticker symbols

        Raises:
            ValueError: If inputs are invalid
        """
        n = len(tickers)

        if len(mu) != n:
            raise ValueError(f"mu length ({len(mu)}) != number of tickers ({n})")

        if cov.shape != (n, n):
            raise ValueError(f"cov shape ({cov.shape}) != ({n}, {n})")

        # Check for NaN
        if np.any(np.isnan(mu)):
            raise ValueError("mu contains NaN values")

        if np.any(np.isnan(cov)):
            raise ValueError("cov contains NaN values")

        # Check covariance is symmetric
        if not np.allclose(cov, cov.T):
            raise ValueError("Covariance matrix is not symmetric")

    def _ensure_psd(self, cov: np.ndarray, eps: float = 1e-8) -> np.ndarray:
        """Ensure covariance matrix is positive semi-definite.

        Uses eigenvalue clipping to project to nearest PSD matrix.

        Args:
            cov: Covariance matrix
            eps: Minimum eigenvalue

        Returns:
            PSD covariance matrix
        """
        # Eigendecomposition
        eigenvalues, eigenvectors = np.linalg.eigh(cov)

        # Clip negative eigenvalues
        eigenvalues = np.maximum(eigenvalues, eps)

        # Reconstruct
        cov_psd = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T

        # Ensure symmetry
        cov_psd = (cov_psd + cov_psd.T) / 2

        return cov_psd


# Import here to avoid circular imports
from engine.optimizer.constraints import PortfolioConstraints
