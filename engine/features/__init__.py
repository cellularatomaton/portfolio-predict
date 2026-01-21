"""
Feature engineering module for Portfolio Predict.

Provides feature extraction pipelines for Polymarket and instrument data,
with strict leakage prevention through point-in-time semantics.
"""

from engine.features.pipeline import (
    FeatureEngineer,
    LeakageGuard,
    FeatureSet,
)
from engine.features.polymarket import PolymarketFeatures
from engine.features.instrument import InstrumentFeatures
from engine.features.target import TargetBuilder

__all__ = [
    "FeatureEngineer",
    "LeakageGuard",
    "FeatureSet",
    "PolymarketFeatures",
    "InstrumentFeatures",
    "TargetBuilder",
]
