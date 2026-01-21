"""
Model module for Portfolio Predict.

Provides prediction models for expected returns including Ridge regression,
Elastic Net, rolling correlation baselines, and model artifacts management.
"""

from engine.models.base import (
    BaseModel,
    ModelArtifact,
    PredictionResult,
    DiagnosticMetrics,
)
from engine.models.ridge import RidgeModel
from engine.models.elastic_net import ElasticNetModel
from engine.models.rolling_corr import RollingCorrelationModel
from engine.models.registry import ModelRegistry, get_model
from engine.models.artifacts import ArtifactManager

__all__ = [
    "BaseModel",
    "ModelArtifact",
    "PredictionResult",
    "DiagnosticMetrics",
    "RidgeModel",
    "ElasticNetModel",
    "RollingCorrelationModel",
    "ModelRegistry",
    "get_model",
    "ArtifactManager",
]
