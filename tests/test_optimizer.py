"""
Tests for portfolio optimizer.
"""

from typing import Dict, List

import numpy as np
import pandas as pd
import pytest

from engine.optimizer.base import BaseOptimizer, OptimizationResult
from engine.optimizer.mean_variance import MeanVarianceOptimizer
from engine.optimizer.max_sharpe import MaxSharpeOptimizer
from engine.optimizer.risk_models import (
    LedoitWolfRiskModel,
    SampleRiskModel,
    ExponentialRiskModel,
)
from engine.optimizer.constraints import PortfolioConstraints, ConstraintBuilder
from engine.optimizer.calibration import RiskAversionCalibrator


class TestPortfolioConstraints:
    """Tests for portfolio constraints."""

    def test_default_constraints(self):
        """Test default constraint values."""
        constraints = PortfolioConstraints()

        assert constraints.fully_invested is True
        assert constraints.long_only is True
        assert constraints.max_weight <= 1.0
        assert constraints.min_weight >= 0.0

    def test_custom_constraints(self):
        """Test custom constraint configuration."""
        constraints = PortfolioConstraints(
            max_weight=0.25,
            min_weight=0.02,
            sector_caps={"equity": 0.6, "bonds": 0.4},
            max_turnover=0.3,
        )

        assert constraints.max_weight == 0.25
        assert constraints.min_weight == 0.02
        assert constraints.sector_caps["equity"] == 0.6
        assert constraints.max_turnover == 0.3

    def test_constraint_validation(self):
        """Test constraint validation."""
        # max_weight must be > min_weight
        with pytest.raises(ValueError):
            PortfolioConstraints(max_weight=0.1, min_weight=0.2)


class TestConstraintBuilder:
    """Tests for constraint builder."""

    def test_build_long_only_constraint(self, sample_tickers: List[str]):
        """Test building long-only constraint."""
        builder = ConstraintBuilder(n_assets=len(sample_tickers))

        constraints = builder.build(
            PortfolioConstraints(long_only=True)
        )

        # Should have lower bound of 0
        assert "bounds" in constraints
        for lb, ub in constraints["bounds"]:
            assert lb >= 0

    def test_build_max_weight_constraint(self, sample_tickers: List[str]):
        """Test building max weight constraint."""
        builder = ConstraintBuilder(n_assets=len(sample_tickers))

        constraints = builder.build(
            PortfolioConstraints(max_weight=0.25)
        )

        # Should have upper bound of 0.25
        for lb, ub in constraints["bounds"]:
            assert ub <= 0.25

    def test_build_sector_cap_constraint(self, sample_tickers: List[str]):
        """Test building sector cap constraints."""
        sector_map = {
            "SPY": "equity",
            "QQQ": "equity",
            "IWM": "equity",
            "TLT": "bonds",
            "GLD": "alternatives",
        }

        builder = ConstraintBuilder(
            n_assets=len(sample_tickers),
            sector_map=sector_map,
        )

        constraints = builder.build(
            PortfolioConstraints(sector_caps={"equity": 0.6})
        )

        # Should have sector constraint
        assert "sector_constraints" in constraints or len(constraints.get("A_ub", [])) > 0


class TestRiskModels:
    """Tests for risk model estimation."""

    def test_ledoit_wolf_psd(self, sample_returns: pd.DataFrame):
        """Test Ledoit-Wolf produces positive semi-definite matrix."""
        model = LedoitWolfRiskModel()
        cov = model.estimate(sample_returns)

        # Check PSD via eigenvalues
        eigenvalues = np.linalg.eigvalsh(cov)
        assert np.all(eigenvalues >= -1e-10)  # Allow small numerical errors

    def test_ledoit_wolf_shape(self, sample_returns: pd.DataFrame):
        """Test Ledoit-Wolf returns correct shape."""
        model = LedoitWolfRiskModel()
        cov = model.estimate(sample_returns)

        n_assets = sample_returns.shape[1]
        assert cov.shape == (n_assets, n_assets)

    def test_sample_covariance(self, sample_returns: pd.DataFrame):
        """Test sample covariance estimation."""
        model = SampleRiskModel()
        cov = model.estimate(sample_returns)

        n_assets = sample_returns.shape[1]
        assert cov.shape == (n_assets, n_assets)

        # Should be symmetric
        assert np.allclose(cov, cov.T)

    def test_exponential_covariance(self, sample_returns: pd.DataFrame):
        """Test exponentially-weighted covariance."""
        model = ExponentialRiskModel(halflife=60)
        cov = model.estimate(sample_returns)

        n_assets = sample_returns.shape[1]
        assert cov.shape == (n_assets, n_assets)

        # Should be PSD
        eigenvalues = np.linalg.eigvalsh(cov)
        assert np.all(eigenvalues >= -1e-10)


class TestMeanVarianceOptimizer:
    """Tests for mean-variance optimizer."""

    def test_optimization_feasible(
        self,
        sample_mu: np.ndarray,
        sample_cov: np.ndarray,
        sample_tickers: List[str],
    ):
        """Test that optimization produces feasible solution."""
        optimizer = MeanVarianceOptimizer(risk_aversion=2.5)

        constraints = PortfolioConstraints(
            max_weight=0.25,
            long_only=True,
        )

        result = optimizer.optimize(
            mu=sample_mu,
            cov=sample_cov,
            tickers=sample_tickers,
            constraints=constraints,
        )

        assert result is not None
        assert result.weights is not None

        # Weights should sum to 1
        assert np.isclose(result.weights.sum(), 1.0, atol=1e-6)

        # Weights should be non-negative (long-only)
        assert np.all(result.weights >= -1e-6)

        # Weights should respect max_weight
        assert np.all(result.weights <= 0.25 + 1e-6)

    def test_optimization_with_transaction_costs(
        self,
        sample_mu: np.ndarray,
        sample_cov: np.ndarray,
        sample_tickers: List[str],
    ):
        """Test optimization with transaction costs."""
        optimizer = MeanVarianceOptimizer(
            risk_aversion=2.5,
            transaction_cost=0.001,
        )

        # Previous weights
        prev_weights = np.ones(len(sample_tickers)) / len(sample_tickers)

        constraints = PortfolioConstraints(max_weight=0.3)

        result = optimizer.optimize(
            mu=sample_mu,
            cov=sample_cov,
            tickers=sample_tickers,
            constraints=constraints,
            prev_weights=prev_weights,
        )

        # Result should still be valid
        assert np.isclose(result.weights.sum(), 1.0, atol=1e-6)

    def test_optimization_with_turnover_constraint(
        self,
        sample_mu: np.ndarray,
        sample_cov: np.ndarray,
        sample_tickers: List[str],
    ):
        """Test optimization with turnover constraint."""
        optimizer = MeanVarianceOptimizer(risk_aversion=2.5)

        prev_weights = np.ones(len(sample_tickers)) / len(sample_tickers)

        constraints = PortfolioConstraints(
            max_weight=0.3,
            max_turnover=0.1,  # 10% turnover limit
        )

        result = optimizer.optimize(
            mu=sample_mu,
            cov=sample_cov,
            tickers=sample_tickers,
            constraints=constraints,
            prev_weights=prev_weights,
        )

        # Turnover should be within limit
        turnover = np.sum(np.abs(result.weights - prev_weights))
        assert turnover <= 0.1 + 1e-4  # Allow small tolerance

    def test_diagnostics(
        self,
        sample_mu: np.ndarray,
        sample_cov: np.ndarray,
        sample_tickers: List[str],
    ):
        """Test optimizer diagnostics."""
        optimizer = MeanVarianceOptimizer(risk_aversion=2.5)

        result = optimizer.optimize(
            mu=sample_mu,
            cov=sample_cov,
            tickers=sample_tickers,
            constraints=PortfolioConstraints(),
        )

        # Should have expected return and volatility
        assert result.expected_return is not None
        assert result.expected_volatility is not None

        # Volatility should be positive
        assert result.expected_volatility > 0


class TestMaxSharpeOptimizer:
    """Tests for max-Sharpe optimizer."""

    def test_optimization_feasible(
        self,
        sample_mu: np.ndarray,
        sample_cov: np.ndarray,
        sample_tickers: List[str],
    ):
        """Test that max-Sharpe produces feasible solution."""
        optimizer = MaxSharpeOptimizer(risk_free_rate=0.05)

        constraints = PortfolioConstraints(
            max_weight=0.3,
            long_only=True,
        )

        result = optimizer.optimize(
            mu=sample_mu,
            cov=sample_cov,
            tickers=sample_tickers,
            constraints=constraints,
        )

        assert result is not None
        assert np.isclose(result.weights.sum(), 1.0, atol=1e-6)
        assert np.all(result.weights >= -1e-6)
        assert np.all(result.weights <= 0.3 + 1e-6)

    def test_sharpe_ratio_calculation(
        self,
        sample_mu: np.ndarray,
        sample_cov: np.ndarray,
        sample_tickers: List[str],
    ):
        """Test Sharpe ratio calculation."""
        rf = 0.05
        optimizer = MaxSharpeOptimizer(risk_free_rate=rf)

        result = optimizer.optimize(
            mu=sample_mu,
            cov=sample_cov,
            tickers=sample_tickers,
            constraints=PortfolioConstraints(max_weight=0.3),
        )

        # Manual Sharpe calculation
        port_return = result.weights @ sample_mu
        port_vol = np.sqrt(result.weights @ sample_cov @ result.weights)
        expected_sharpe = (port_return - rf) / port_vol

        assert result.sharpe_ratio is not None
        assert np.isclose(result.sharpe_ratio, expected_sharpe, rtol=0.01)


class TestRiskAversionCalibrator:
    """Tests for risk aversion calibration."""

    def test_calibration_produces_valid_lambda(
        self,
        sample_returns: pd.DataFrame,
    ):
        """Test calibration produces valid risk aversion."""
        calibrator = RiskAversionCalibrator(
            target_volatility=0.15,
            lambda_range=(0.1, 10.0),
        )

        # Get covariance
        cov = sample_returns.cov().values

        # Get expected returns (simple mean)
        mu = sample_returns.mean().values

        best_lambda = calibrator.calibrate(mu=mu, cov=cov)

        assert best_lambda is not None
        assert 0.1 <= best_lambda <= 10.0

    def test_calibration_respects_target_vol(
        self,
        sample_returns: pd.DataFrame,
    ):
        """Test calibration achieves target volatility."""
        target_vol = 0.12
        calibrator = RiskAversionCalibrator(
            target_volatility=target_vol,
            lambda_range=(0.1, 50.0),
        )

        cov = sample_returns.cov().values
        mu = sample_returns.mean().values * 252  # Annualize

        best_lambda = calibrator.calibrate(mu=mu, cov=cov * 252)

        # Verify by running optimization
        optimizer = MeanVarianceOptimizer(risk_aversion=best_lambda)
        result = optimizer.optimize(
            mu=mu,
            cov=cov * 252,
            tickers=sample_returns.columns.tolist(),
            constraints=PortfolioConstraints(max_weight=0.3),
        )

        # Should be close to target vol (within 5%)
        assert abs(result.expected_volatility - target_vol) < 0.05


class TestOptimizationResult:
    """Tests for optimization result structure."""

    def test_result_contains_required_fields(
        self,
        sample_mu: np.ndarray,
        sample_cov: np.ndarray,
        sample_tickers: List[str],
    ):
        """Test result contains all required fields."""
        optimizer = MeanVarianceOptimizer(risk_aversion=2.5)

        result = optimizer.optimize(
            mu=sample_mu,
            cov=sample_cov,
            tickers=sample_tickers,
            constraints=PortfolioConstraints(),
        )

        assert hasattr(result, "weights")
        assert hasattr(result, "tickers")
        assert hasattr(result, "expected_return")
        assert hasattr(result, "expected_volatility")
        assert hasattr(result, "status")

    def test_result_to_dataframe(
        self,
        sample_mu: np.ndarray,
        sample_cov: np.ndarray,
        sample_tickers: List[str],
    ):
        """Test converting result to DataFrame."""
        optimizer = MeanVarianceOptimizer(risk_aversion=2.5)

        result = optimizer.optimize(
            mu=sample_mu,
            cov=sample_cov,
            tickers=sample_tickers,
            constraints=PortfolioConstraints(),
        )

        df = result.to_dataframe()

        assert isinstance(df, pd.DataFrame)
        assert "ticker" in df.columns
        assert "weight" in df.columns
        assert len(df) == len(sample_tickers)


class TestEdgeCases:
    """Tests for edge cases."""

    def test_single_asset(self):
        """Test optimization with single asset."""
        optimizer = MeanVarianceOptimizer(risk_aversion=2.5)

        result = optimizer.optimize(
            mu=np.array([0.08]),
            cov=np.array([[0.04]]),
            tickers=["SPY"],
            constraints=PortfolioConstraints(),
        )

        # Single asset should get 100% weight
        assert np.isclose(result.weights[0], 1.0)

    def test_negative_expected_returns(self, sample_cov: np.ndarray, sample_tickers: List[str]):
        """Test optimization with negative expected returns."""
        optimizer = MeanVarianceOptimizer(risk_aversion=2.5)

        # All negative returns
        mu = np.array([-0.05, -0.03, -0.02, -0.04, -0.01])

        result = optimizer.optimize(
            mu=mu,
            cov=sample_cov,
            tickers=sample_tickers,
            constraints=PortfolioConstraints(max_weight=0.3),
        )

        # Should still produce valid weights
        assert np.isclose(result.weights.sum(), 1.0, atol=1e-6)

    def test_identical_assets(self):
        """Test optimization with identical assets."""
        optimizer = MeanVarianceOptimizer(risk_aversion=2.5)

        n = 5
        mu = np.ones(n) * 0.08
        cov = np.eye(n) * 0.04

        result = optimizer.optimize(
            mu=mu,
            cov=cov,
            tickers=[f"ASSET{i}" for i in range(n)],
            constraints=PortfolioConstraints(max_weight=0.3),
        )

        # With identical assets, weights should be equal
        assert np.allclose(result.weights, np.ones(n) / n, atol=1e-4)
