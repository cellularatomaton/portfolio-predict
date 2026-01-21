"""
Risk models for Portfolio Predict.

Provides covariance estimation methods including Ledoit-Wolf shrinkage,
sample covariance, and exponentially-weighted models.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


class RiskModel(ABC):
    """Abstract base class for risk models."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Model name."""
        ...

    @abstractmethod
    def estimate(
        self,
        returns: pd.DataFrame,
        **kwargs: Any,
    ) -> np.ndarray:
        """Estimate covariance matrix.

        Args:
            returns: DataFrame of returns (dates x tickers)
            **kwargs: Additional parameters

        Returns:
            Covariance matrix
        """
        ...

    def _ensure_psd(self, cov: np.ndarray, eps: float = 1e-8) -> np.ndarray:
        """Ensure covariance matrix is positive semi-definite.

        Args:
            cov: Covariance matrix
            eps: Minimum eigenvalue

        Returns:
            PSD covariance matrix
        """
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        eigenvalues = np.maximum(eigenvalues, eps)
        cov_psd = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
        return (cov_psd + cov_psd.T) / 2


class LedoitWolfRiskModel(RiskModel):
    """Ledoit-Wolf shrinkage estimator.

    Shrinks sample covariance toward scaled identity matrix
    with optimal shrinkage intensity.
    """

    def __init__(self, shrinkage: Optional[float] = None):
        """Initialize Ledoit-Wolf model.

        Args:
            shrinkage: Fixed shrinkage intensity (None for automatic)
        """
        self.shrinkage = shrinkage
        self._estimated_shrinkage: Optional[float] = None

    @property
    def name(self) -> str:
        return "ledoit_wolf"

    def estimate(
        self,
        returns: pd.DataFrame,
        **kwargs: Any,
    ) -> np.ndarray:
        """Estimate covariance with Ledoit-Wolf shrinkage.

        Args:
            returns: DataFrame of returns

        Returns:
            Shrunk covariance matrix
        """
        from sklearn.covariance import LedoitWolf

        # Handle missing values
        returns_clean = returns.dropna()

        if len(returns_clean) < 2:
            # Not enough data, return identity scaled by average variance
            n = returns.shape[1]
            return np.eye(n) * 0.04 / 252  # Assume 20% annual vol

        X = returns_clean.values

        if self.shrinkage is not None:
            # Use fixed shrinkage
            sample_cov = np.cov(X.T)
            n = X.shape[1]

            # Target: scaled identity
            mu = np.trace(sample_cov) / n
            target = mu * np.eye(n)

            # Shrink
            cov = self.shrinkage * target + (1 - self.shrinkage) * sample_cov
            self._estimated_shrinkage = self.shrinkage
        else:
            # Use sklearn's automatic shrinkage
            lw = LedoitWolf()
            lw.fit(X)
            cov = lw.covariance_
            self._estimated_shrinkage = lw.shrinkage_

        return self._ensure_psd(cov)

    @property
    def estimated_shrinkage(self) -> Optional[float]:
        """Get the estimated shrinkage intensity."""
        return self._estimated_shrinkage


class SampleRiskModel(RiskModel):
    """Simple sample covariance estimator."""

    def __init__(self, min_periods: int = 20):
        """Initialize sample covariance model.

        Args:
            min_periods: Minimum periods for valid estimate
        """
        self.min_periods = min_periods

    @property
    def name(self) -> str:
        return "sample"

    def estimate(
        self,
        returns: pd.DataFrame,
        **kwargs: Any,
    ) -> np.ndarray:
        """Estimate sample covariance matrix.

        Args:
            returns: DataFrame of returns

        Returns:
            Sample covariance matrix
        """
        # Use pandas cov which handles missing values
        cov_df = returns.cov(min_periods=self.min_periods)

        # Fill any remaining NaN with average covariance
        if cov_df.isna().any().any():
            avg_var = cov_df.values.diagonal().mean()
            cov_df = cov_df.fillna(0)
            np.fill_diagonal(cov_df.values, avg_var)

        return self._ensure_psd(cov_df.values)


class ExponentialRiskModel(RiskModel):
    """Exponentially-weighted covariance estimator."""

    def __init__(
        self,
        halflife: int = 63,
        min_periods: int = 20,
    ):
        """Initialize exponential covariance model.

        Args:
            halflife: Halflife in days for exponential weighting
            min_periods: Minimum periods for valid estimate
        """
        self.halflife = halflife
        self.min_periods = min_periods

    @property
    def name(self) -> str:
        return "exponential"

    def estimate(
        self,
        returns: pd.DataFrame,
        **kwargs: Any,
    ) -> np.ndarray:
        """Estimate exponentially-weighted covariance.

        Args:
            returns: DataFrame of returns

        Returns:
            EWM covariance matrix
        """
        # Use pandas EWM
        ewm = returns.ewm(halflife=self.halflife, min_periods=self.min_periods)

        # Get the covariance at the last timestamp
        # pandas ewm.cov() returns a Series for each pair, we need to restructure
        n = returns.shape[1]
        tickers = returns.columns

        # Compute pairwise covariances
        cov_matrix = np.zeros((n, n))

        for i, ticker_i in enumerate(tickers):
            for j, ticker_j in enumerate(tickers):
                if i <= j:
                    # Compute ewm covariance
                    cov_series = returns[ticker_i].ewm(
                        halflife=self.halflife,
                        min_periods=self.min_periods
                    ).cov(returns[ticker_j])

                    # Use last value
                    cov_value = cov_series.iloc[-1] if len(cov_series) > 0 else 0
                    cov_matrix[i, j] = cov_value
                    cov_matrix[j, i] = cov_value

        # Handle any NaN
        cov_matrix = np.nan_to_num(cov_matrix, nan=0)

        return self._ensure_psd(cov_matrix)


class FactorRiskModel(RiskModel):
    """Factor-based risk model using PCA."""

    def __init__(
        self,
        n_factors: int = 5,
        min_periods: int = 60,
    ):
        """Initialize factor risk model.

        Args:
            n_factors: Number of factors to use
            min_periods: Minimum periods for estimation
        """
        self.n_factors = n_factors
        self.min_periods = min_periods
        self._factor_loadings: Optional[np.ndarray] = None
        self._specific_variance: Optional[np.ndarray] = None

    @property
    def name(self) -> str:
        return "factor"

    def estimate(
        self,
        returns: pd.DataFrame,
        **kwargs: Any,
    ) -> np.ndarray:
        """Estimate factor-based covariance.

        Args:
            returns: DataFrame of returns

        Returns:
            Factor covariance matrix
        """
        from sklearn.decomposition import PCA

        returns_clean = returns.dropna()

        if len(returns_clean) < self.min_periods:
            return SampleRiskModel().estimate(returns)

        X = returns_clean.values
        n_assets = X.shape[1]

        # Limit factors to min of requested and assets-1
        n_factors = min(self.n_factors, n_assets - 1)

        # PCA
        pca = PCA(n_components=n_factors)
        factors = pca.fit_transform(X)

        # Factor loadings (B)
        self._factor_loadings = pca.components_.T  # n_assets x n_factors

        # Factor covariance
        factor_cov = np.cov(factors.T)  # n_factors x n_factors
        if factor_cov.ndim == 0:
            factor_cov = np.array([[factor_cov]])

        # Specific variance (diagonal)
        reconstructed = X @ self._factor_loadings @ self._factor_loadings.T
        residuals = X - reconstructed
        self._specific_variance = np.var(residuals, axis=0)

        # Total covariance: B * F * B' + D
        cov = (
            self._factor_loadings @ factor_cov @ self._factor_loadings.T
            + np.diag(self._specific_variance)
        )

        return self._ensure_psd(cov)


def get_risk_model(model_type: str, **kwargs: Any) -> RiskModel:
    """Factory function to get risk model by type.

    Args:
        model_type: Model type name
        **kwargs: Model parameters

    Returns:
        RiskModel instance
    """
    models = {
        "ledoit_wolf": LedoitWolfRiskModel,
        "sample": SampleRiskModel,
        "exponential": ExponentialRiskModel,
        "factor": FactorRiskModel,
    }

    if model_type not in models:
        raise ValueError(f"Unknown risk model: {model_type}")

    return models[model_type](**kwargs)
