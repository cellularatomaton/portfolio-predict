"""
Portfolio optimizer module for Portfolio Predict.

Provides mean-variance and max-Sharpe optimization with
constraint handling, risk models, and auto-calibration.
"""

from engine.optimizer.base import BaseOptimizer, OptimizationResult
from engine.optimizer.risk_models import (
    RiskModel,
    LedoitWolfRiskModel,
    SampleRiskModel,
    ExponentialRiskModel,
)
from engine.optimizer.constraints import (
    PortfolioConstraints,
    build_constraints,
)
from engine.optimizer.mean_variance import MeanVarianceOptimizer
from engine.optimizer.max_sharpe import MaxSharpeOptimizer
from engine.optimizer.calibration import (
    AutoCalibrator,
    calibrate_risk_aversion,
)

__all__ = [
    "BaseOptimizer",
    "OptimizationResult",
    "RiskModel",
    "LedoitWolfRiskModel",
    "SampleRiskModel",
    "ExponentialRiskModel",
    "PortfolioConstraints",
    "build_constraints",
    "MeanVarianceOptimizer",
    "MaxSharpeOptimizer",
    "AutoCalibrator",
    "calibrate_risk_aversion",
]
