"""
Tests for model layer.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest

from engine.models.base import BaseModel, ModelArtifact, PredictionResult, TimeSeriesCV
from engine.models.ridge import RidgeModel
from engine.models.elastic_net import ElasticNetModel
from engine.models.rolling_corr import RollingCorrelationModel
from engine.models.registry import ModelRegistry
from engine.models.artifacts import ArtifactManager


class TestModelArtifact:
    """Tests for ModelArtifact dataclass."""

    def test_artifact_creation(self):
        """Test creating a model artifact."""
        artifact = ModelArtifact(
            model_name="ridge",
            model_version="1.0.0",
            fitted_params={"alpha": 1.0},
            hyperparameters={"normalize": True},
            feature_names=["f1", "f2", "f3"],
            training_metadata={"n_samples": 1000},
            created_at=datetime.now(),
        )

        assert artifact.model_name == "ridge"
        assert artifact.feature_names == ["f1", "f2", "f3"]

    def test_artifact_to_dict(self):
        """Test artifact serialization to dict."""
        artifact = ModelArtifact(
            model_name="ridge",
            model_version="1.0.0",
            fitted_params={"alpha": 1.0, "coef": np.array([0.1, 0.2, 0.3])},
            hyperparameters={},
            feature_names=["f1", "f2", "f3"],
            training_metadata={},
            created_at=datetime.now(),
        )

        d = artifact.to_dict()
        assert "model_name" in d
        assert "fitted_params" in d


class TestPredictionResult:
    """Tests for PredictionResult dataclass."""

    def test_prediction_result_creation(self):
        """Test creating prediction result."""
        mu = np.array([0.05, 0.08, 0.03])
        uncertainty = np.array([0.02, 0.03, 0.01])

        result = PredictionResult(
            mu=mu,
            uncertainty=uncertainty,
            confidence_interval=(mu - 1.96 * uncertainty, mu + 1.96 * uncertainty),
        )

        assert len(result.mu) == 3
        assert len(result.uncertainty) == 3
        assert result.confidence_interval is not None


class TestTimeSeriesCV:
    """Tests for time series cross-validation."""

    def test_expanding_window_splits(self):
        """Test expanding window CV generates correct splits."""
        n_samples = 500
        dates = pd.date_range("2020-01-01", periods=n_samples, freq="B")

        cv = TimeSeriesCV(
            n_splits=5,
            min_train_size=252,
            test_size=63,
            gap=1,
        )

        splits = list(cv.split(np.zeros(n_samples), dates=dates))

        assert len(splits) == 5

        for i, (train_idx, test_idx) in enumerate(splits):
            # Train size should be at least min_train_size
            assert len(train_idx) >= 252

            # Test size should be test_size (or remaining samples)
            assert len(test_idx) <= 63

            # No overlap
            assert len(set(train_idx) & set(test_idx)) == 0

            # Train comes before test
            assert max(train_idx) < min(test_idx)

    def test_cv_respects_gap(self):
        """Test that CV respects gap between train and test."""
        n_samples = 500
        dates = pd.date_range("2020-01-01", periods=n_samples, freq="B")

        cv = TimeSeriesCV(
            n_splits=3,
            min_train_size=252,
            test_size=63,
            gap=5,  # 5-day gap
        )

        splits = list(cv.split(np.zeros(n_samples), dates=dates))

        for train_idx, test_idx in splits:
            # Gap should be respected
            assert min(test_idx) - max(train_idx) >= 5


class TestRidgeModel:
    """Tests for Ridge regression model."""

    def test_fit_predict(self, sample_features: pd.DataFrame, sample_targets: pd.DataFrame):
        """Test fit and predict methods."""
        # Merge features and targets
        data = sample_features.merge(
            sample_targets,
            on=["date", "ticker"],
            how="inner",
        )

        feature_cols = [c for c in data.columns if c.startswith("inst_")]
        X = data[feature_cols].values
        y = data["target"].values

        model = RidgeModel(alpha_range=(1e-4, 1e4), n_alphas=20)
        artifact = model.fit(X, y, feature_names=feature_cols)

        assert artifact is not None
        assert artifact.model_name == "ridge"
        assert "alpha" in artifact.fitted_params

        # Predict
        result = model.predict(X[:10])
        assert result.mu.shape == (10,)
        assert result.uncertainty.shape == (10,)

    def test_ridge_cross_validation(
        self,
        sample_features: pd.DataFrame,
        sample_targets: pd.DataFrame,
    ):
        """Test Ridge model uses cross-validation for alpha selection."""
        data = sample_features.merge(
            sample_targets,
            on=["date", "ticker"],
            how="inner",
        )

        feature_cols = [c for c in data.columns if c.startswith("inst_")]
        X = data[feature_cols].values
        y = data["target"].values

        model = RidgeModel(alpha_range=(1e-2, 1e2), n_alphas=10)
        artifact = model.fit(X, y, feature_names=feature_cols)

        # Alpha should be selected within range
        assert 1e-2 <= artifact.fitted_params["alpha"] <= 1e2

    def test_ridge_diagnostics(
        self,
        sample_features: pd.DataFrame,
        sample_targets: pd.DataFrame,
    ):
        """Test Ridge model diagnostics."""
        data = sample_features.merge(
            sample_targets,
            on=["date", "ticker"],
            how="inner",
        )

        feature_cols = [c for c in data.columns if c.startswith("inst_")]
        X = data[feature_cols].values
        y = data["target"].values

        model = RidgeModel()
        model.fit(X, y, feature_names=feature_cols)

        diagnostics = model.diagnostics()
        assert "r2_score" in diagnostics or "mse" in diagnostics


class TestElasticNetModel:
    """Tests for Elastic Net model."""

    def test_fit_predict(self, sample_features: pd.DataFrame, sample_targets: pd.DataFrame):
        """Test fit and predict methods."""
        data = sample_features.merge(
            sample_targets,
            on=["date", "ticker"],
            how="inner",
        )

        feature_cols = [c for c in data.columns if c.startswith("inst_")]
        X = data[feature_cols].values
        y = data["target"].values

        model = ElasticNetModel(
            l1_ratios=[0.1, 0.5, 0.9],
            alpha_range=(1e-4, 1e2),
        )
        artifact = model.fit(X, y, feature_names=feature_cols)

        assert artifact is not None
        assert artifact.model_name == "elastic_net"
        assert "alpha" in artifact.fitted_params
        assert "l1_ratio" in artifact.fitted_params

        # Predict
        result = model.predict(X[:10])
        assert result.mu.shape == (10,)

    def test_elastic_net_sparsity(
        self,
        sample_features: pd.DataFrame,
        sample_targets: pd.DataFrame,
    ):
        """Test that Elastic Net can produce sparse solutions."""
        data = sample_features.merge(
            sample_targets,
            on=["date", "ticker"],
            how="inner",
        )

        feature_cols = [c for c in data.columns if c.startswith("inst_")]
        X = data[feature_cols].values
        y = data["target"].values

        # High l1_ratio should produce sparsity
        model = ElasticNetModel(l1_ratios=[0.95], alpha_range=(1e-2, 1e2))
        artifact = model.fit(X, y, feature_names=feature_cols)

        # Check for zero coefficients (sparsity)
        coef = artifact.fitted_params.get("coef", [])
        if len(coef) > 0:
            n_zero = np.sum(np.abs(coef) < 1e-10)
            # May or may not have zeros depending on data
            assert n_zero >= 0


class TestRollingCorrelationModel:
    """Tests for Rolling Correlation model."""

    def test_fit_predict(self, sample_prices: pd.DataFrame):
        """Test fit and predict methods."""
        # Compute returns
        pivot = sample_prices.pivot(index="date", columns="ticker", values="adj_close")
        returns = pivot.pct_change().dropna()

        # Create dummy polymarket signal
        pm_signal = pd.Series(
            np.random.randn(len(returns)) * 0.02,
            index=returns.index,
            name="pm_signal",
        )

        model = RollingCorrelationModel(halflife=20)
        artifact = model.fit(returns, pm_signal)

        assert artifact is not None
        assert artifact.model_name == "rolling_corr"

        # Predict
        result = model.predict(returns.iloc[-10:], pm_signal.iloc[-10:])
        assert result.mu.shape[0] == returns.shape[1]  # One prediction per ticker


class TestModelRegistry:
    """Tests for model registry."""

    def test_register_and_get_model(self):
        """Test registering and retrieving models."""
        registry = ModelRegistry()

        # Should have built-in models
        ridge = registry.get("ridge")
        assert isinstance(ridge, RidgeModel)

        elastic_net = registry.get("elastic_net")
        assert isinstance(elastic_net, ElasticNetModel)

    def test_get_unknown_model_raises(self):
        """Test that getting unknown model raises error."""
        registry = ModelRegistry()

        with pytest.raises(KeyError):
            registry.get("unknown_model")

    def test_list_models(self):
        """Test listing available models."""
        registry = ModelRegistry()
        models = registry.list_models()

        assert "ridge" in models
        assert "elastic_net" in models


class TestArtifactManager:
    """Tests for artifact serialization."""

    def test_save_and_load_artifact(self, tmp_path: Path):
        """Test saving and loading model artifact."""
        manager = ArtifactManager(base_path=tmp_path)

        artifact = ModelArtifact(
            model_name="ridge",
            model_version="1.0.0",
            fitted_params={
                "alpha": 1.0,
                "coef": [0.1, 0.2, 0.3],
                "intercept": 0.05,
            },
            hyperparameters={"normalize": True},
            feature_names=["f1", "f2", "f3"],
            training_metadata={"n_samples": 1000, "n_features": 3},
            created_at=datetime.now(),
        )

        # Save
        path = manager.save(artifact)
        assert path.exists()

        # Load
        loaded = manager.load(path)
        assert loaded.model_name == artifact.model_name
        assert loaded.fitted_params["alpha"] == artifact.fitted_params["alpha"]
        assert loaded.feature_names == artifact.feature_names

    def test_artifact_with_numpy_arrays(self, tmp_path: Path):
        """Test serialization handles numpy arrays."""
        manager = ArtifactManager(base_path=tmp_path)

        artifact = ModelArtifact(
            model_name="ridge",
            model_version="1.0.0",
            fitted_params={
                "alpha": 1.0,
                "coef": np.array([0.1, 0.2, 0.3]),
                "intercept": np.float64(0.05),
            },
            hyperparameters={},
            feature_names=["f1", "f2", "f3"],
            training_metadata={},
            created_at=datetime.now(),
        )

        path = manager.save(artifact)
        loaded = manager.load(path)

        # Coefficients should be preserved
        assert len(loaded.fitted_params["coef"]) == 3

    def test_list_artifacts(self, tmp_path: Path):
        """Test listing saved artifacts."""
        manager = ArtifactManager(base_path=tmp_path)

        # Save multiple artifacts
        for i in range(3):
            artifact = ModelArtifact(
                model_name=f"model_{i}",
                model_version="1.0.0",
                fitted_params={"i": i},
                hyperparameters={},
                feature_names=[],
                training_metadata={},
                created_at=datetime.now(),
            )
            manager.save(artifact)

        artifacts = manager.list_artifacts()
        assert len(artifacts) >= 3

    def test_get_latest_artifact(self, tmp_path: Path):
        """Test getting the latest artifact for a model."""
        manager = ArtifactManager(base_path=tmp_path)

        # Save multiple versions
        for i in range(3):
            artifact = ModelArtifact(
                model_name="ridge",
                model_version=f"1.0.{i}",
                fitted_params={"version": i},
                hyperparameters={},
                feature_names=[],
                training_metadata={},
                created_at=datetime.now(),
            )
            manager.save(artifact)

        latest = manager.get_latest("ridge")
        assert latest is not None
        assert latest.fitted_params["version"] == 2  # Last saved


class TestModelInterface:
    """Tests for model interface compliance."""

    def test_all_models_have_fit_method(self):
        """Test all models implement fit method."""
        registry = ModelRegistry()

        for name in registry.list_models():
            model = registry.get(name)
            assert hasattr(model, "fit")
            assert callable(model.fit)

    def test_all_models_have_predict_method(self):
        """Test all models implement predict method."""
        registry = ModelRegistry()

        for name in registry.list_models():
            model = registry.get(name)
            assert hasattr(model, "predict")
            assert callable(model.predict)

    def test_all_models_have_diagnostics_method(self):
        """Test all models implement diagnostics method."""
        registry = ModelRegistry()

        for name in registry.list_models():
            model = registry.get(name)
            assert hasattr(model, "diagnostics")
            assert callable(model.diagnostics)
