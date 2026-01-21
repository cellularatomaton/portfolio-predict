"""
Configuration module for Portfolio Predict.

Provides Pydantic models for config validation, YAML loading,
and auto-estimation of default values.
"""

from engine.config.schema import (
    Config,
    UniverseConfig,
    PolymarketConfig,
    RebalancingConfig,
    ModelConfig,
    OptimizerConfig,
    ConstraintsConfig,
    ProvidersConfig,
    RebalanceCadence,
    OptimizationStyle,
    RiskModelType,
)
from engine.config.loader import ConfigLoader, load_config, resolve_config
from engine.config.defaults import estimate_defaults, get_default_config

__all__ = [
    "Config",
    "UniverseConfig",
    "PolymarketConfig",
    "RebalancingConfig",
    "ModelConfig",
    "OptimizerConfig",
    "ConstraintsConfig",
    "ProvidersConfig",
    "RebalanceCadence",
    "OptimizationStyle",
    "RiskModelType",
    "ConfigLoader",
    "load_config",
    "resolve_config",
    "estimate_defaults",
    "get_default_config",
]
