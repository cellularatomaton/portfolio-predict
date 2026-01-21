"""
Base model interfaces for Portfolio Predict.

Defines abstract base classes and data structures for prediction models.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class ModelArtifact:
    """Serializable model artifact for persistence."""

    model_name: str
    model_version: str
    fitted_params: Dict[str, Any]
    hyperparameters: Dict[str, Any]
    feature_names: List[str]
    training_metadata: Dict[str, Any]
    created_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "fitted_params": self._serialize_params(self.fitted_params),
            "hyperparameters": self.hyperparameters,
            "feature_names": self.feature_names,
            "training_metadata": self.training_metadata,
            "created_at": self.created_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelArtifact":
        """Create from dictionary."""
        return cls(
            model_name=data["model_name"],
            model_version=data["model_version"],
            fitted_params=cls._deserialize_params(data["fitted_params"]),
            hyperparameters=data["hyperparameters"],
            feature_names=data["feature_names"],
            training_metadata=data["training_metadata"],
            created_at=datetime.fromisoformat(data["created_at"]),
        )

    @staticmethod
    def _serialize_params(params: Dict[str, Any]) -> Dict[str, Any]:
        """Serialize parameters, converting numpy arrays to lists."""
        serialized = {}
        for key, value in params.items():
            if isinstance(value, np.ndarray):
                serialized[key] = {"__ndarray__": True, "data": value.tolist()}
            elif isinstance(value, (np.floating, np.integer)):
                serialized[key] = float(value)
            else:
                serialized[key] = value
        return serialized

    @staticmethod
    def _deserialize_params(params: Dict[str, Any]) -> Dict[str, Any]:
        """Deserialize parameters, converting lists back to numpy arrays."""
        deserialized = {}
        for key, value in params.items():
            if isinstance(value, dict) and value.get("__ndarray__"):
                deserialized[key] = np.array(value["data"])
            else:
                deserialized[key] = value
        return deserialized


@dataclass
class PredictionResult:
    """Result of model prediction."""

    mu: np.ndarray  # Expected returns
    uncertainty: np.ndarray  # Prediction uncertainty (std)
    confidence_interval: Optional[Tuple[np.ndarray, np.ndarray]] = None
    tickers: Optional[List[str]] = None
    as_of_date: Optional[datetime] = None

    def to_dataframe(self) -> pd.DataFrame:
        """Convert to DataFrame."""
        data = {
            "expected_return": self.mu,
            "uncertainty": self.uncertainty,
        }

        if self.confidence_interval:
            data["ci_lower"] = self.confidence_interval[0]
            data["ci_upper"] = self.confidence_interval[1]

        df = pd.DataFrame(data)

        if self.tickers:
            df["ticker"] = self.tickers

        if self.as_of_date:
            df["date"] = self.as_of_date

        return df


@dataclass
class DiagnosticMetrics:
    """Model diagnostic metrics."""

    r2_score: float
    mse: float
    mae: float
    information_coefficient: float  # Spearman correlation
    hit_rate: float  # Percentage of correct direction predictions
    feature_importance: Optional[Dict[str, float]] = None
    residual_stats: Optional[Dict[str, float]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "r2_score": self.r2_score,
            "mse": self.mse,
            "mae": self.mae,
            "information_coefficient": self.information_coefficient,
            "hit_rate": self.hit_rate,
            "feature_importance": self.feature_importance,
            "residual_stats": self.residual_stats,
        }


class BaseModel(ABC):
    """Abstract base class for prediction models."""

    def __init__(self, **kwargs: Any):
        """Initialize model with hyperparameters.

        Args:
            **kwargs: Model-specific hyperparameters
        """
        self.hyperparameters = kwargs
        self._is_fitted = False
        self._feature_names: List[str] = []
        self._artifact: Optional[ModelArtifact] = None

    @property
    @abstractmethod
    def name(self) -> str:
        """Model name."""
        ...

    @property
    @abstractmethod
    def version(self) -> str:
        """Model version."""
        ...

    @property
    def is_fitted(self) -> bool:
        """Check if model is fitted."""
        return self._is_fitted

    @abstractmethod
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "BaseModel":
        """Fit the model.

        Args:
            X: Feature DataFrame
            y: Target series
            sample_weight: Optional sample weights

        Returns:
            Self for chaining
        """
        ...

    @abstractmethod
    def predict(
        self,
        X: pd.DataFrame,
        return_uncertainty: bool = True,
    ) -> PredictionResult:
        """Generate predictions.

        Args:
            X: Feature DataFrame
            return_uncertainty: Whether to compute uncertainty

        Returns:
            PredictionResult with predictions
        """
        ...

    @abstractmethod
    def get_params(self) -> Dict[str, Any]:
        """Get fitted model parameters.

        Returns:
            Dictionary of parameters
        """
        ...

    @abstractmethod
    def set_params(self, params: Dict[str, Any]) -> None:
        """Set model parameters from artifact.

        Args:
            params: Dictionary of parameters
        """
        ...

    def diagnostics(
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> DiagnosticMetrics:
        """Compute diagnostic metrics.

        Args:
            X: Feature DataFrame
            y: True target values

        Returns:
            DiagnosticMetrics object
        """
        from scipy import stats as scipy_stats
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

        if not self.is_fitted:
            raise ValueError("Model must be fitted before computing diagnostics")

        predictions = self.predict(X, return_uncertainty=False)
        y_pred = predictions.mu

        # Basic metrics
        r2 = r2_score(y, y_pred)
        mse = mean_squared_error(y, y_pred)
        mae = mean_absolute_error(y, y_pred)

        # Information coefficient (rank correlation)
        ic, _ = scipy_stats.spearmanr(y, y_pred)

        # Hit rate (direction accuracy)
        hit_rate = np.mean(np.sign(y) == np.sign(y_pred))

        # Residual statistics
        residuals = y - y_pred
        residual_stats = {
            "mean": float(np.mean(residuals)),
            "std": float(np.std(residuals)),
            "skew": float(scipy_stats.skew(residuals)),
            "kurtosis": float(scipy_stats.kurtosis(residuals)),
        }

        return DiagnosticMetrics(
            r2_score=float(r2),
            mse=float(mse),
            mae=float(mae),
            information_coefficient=float(ic) if not np.isnan(ic) else 0.0,
            hit_rate=float(hit_rate),
            residual_stats=residual_stats,
        )

    def create_artifact(
        self,
        training_metadata: Optional[Dict[str, Any]] = None,
    ) -> ModelArtifact:
        """Create model artifact for persistence.

        Args:
            training_metadata: Optional metadata about training

        Returns:
            ModelArtifact object
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before creating artifact")

        self._artifact = ModelArtifact(
            model_name=self.name,
            model_version=self.version,
            fitted_params=self.get_params(),
            hyperparameters=self.hyperparameters,
            feature_names=self._feature_names,
            training_metadata=training_metadata or {},
        )

        return self._artifact

    def load_artifact(self, artifact: ModelArtifact) -> "BaseModel":
        """Load model from artifact.

        Args:
            artifact: ModelArtifact to load

        Returns:
            Self for chaining
        """
        if artifact.model_name != self.name:
            raise ValueError(
                f"Artifact model name '{artifact.model_name}' "
                f"doesn't match model '{self.name}'"
            )

        self.set_params(artifact.fitted_params)
        self._feature_names = artifact.feature_names
        self.hyperparameters = artifact.hyperparameters
        self._artifact = artifact
        self._is_fitted = True

        return self


class TimeSeriesCV:
    """Time series cross-validation with expanding window."""

    def __init__(
        self,
        n_splits: int = 5,
        min_train_size: Optional[int] = None,
        max_train_size: Optional[int] = None,
        test_size: int = 1,
        gap: int = 0,
    ):
        """Initialize cross-validator.

        Args:
            n_splits: Number of splits
            min_train_size: Minimum training samples
            max_train_size: Maximum training samples (None for expanding)
            test_size: Number of test samples per split
            gap: Gap between train and test
        """
        self.n_splits = n_splits
        self.min_train_size = min_train_size
        self.max_train_size = max_train_size
        self.test_size = test_size
        self.gap = gap

    def split(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        groups: Optional[np.ndarray] = None,
    ):
        """Generate train/test indices.

        Args:
            X: Features
            y: Targets (unused)
            groups: Groups (unused)

        Yields:
            Tuple of (train_indices, test_indices)
        """
        n_samples = len(X)

        # Calculate split points
        test_starts = []
        step = (n_samples - (self.min_train_size or 0) - self.test_size) // self.n_splits

        for i in range(self.n_splits):
            test_start = (
                (self.min_train_size or n_samples // (self.n_splits + 1))
                + i * step
                + self.gap
            )
            if test_start + self.test_size <= n_samples:
                test_starts.append(test_start)

        for test_start in test_starts:
            train_end = test_start - self.gap

            if self.max_train_size:
                train_start = max(0, train_end - self.max_train_size)
            else:
                train_start = 0

            train_indices = np.arange(train_start, train_end)
            test_indices = np.arange(test_start, min(test_start + self.test_size, n_samples))

            if len(train_indices) > 0 and len(test_indices) > 0:
                yield train_indices, test_indices

    def get_n_splits(
        self,
        X: Optional[pd.DataFrame] = None,
        y: Optional[pd.Series] = None,
        groups: Optional[np.ndarray] = None,
    ) -> int:
        """Get number of splits."""
        return self.n_splits
