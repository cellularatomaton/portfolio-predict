"""
Elastic Net model for Portfolio Predict.

Implements Elastic Net regression with 2D grid search over
alpha and l1_ratio, providing sparse feature selection.
"""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNetCV
from sklearn.preprocessing import StandardScaler

from engine.models.base import BaseModel, DiagnosticMetrics, PredictionResult, TimeSeriesCV


class ElasticNetModel(BaseModel):
    """Elastic Net regression with automatic hyperparameter tuning."""

    DEFAULT_L1_RATIOS = [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99]

    def __init__(
        self,
        l1_ratios: Optional[List[float]] = None,
        n_alphas: int = 50,
        cv_folds: int = 5,
        max_iter: int = 10000,
        tol: float = 1e-4,
        fit_intercept: bool = True,
        normalize_features: bool = True,
        **kwargs: Any,
    ):
        """Initialize Elastic Net model.

        Args:
            l1_ratios: List of l1_ratio values to try (0 = Ridge, 1 = Lasso)
            n_alphas: Number of alpha values to try
            cv_folds: Number of cross-validation folds
            max_iter: Maximum iterations for optimization
            tol: Tolerance for convergence
            fit_intercept: Whether to fit intercept
            normalize_features: Whether to standardize features
            **kwargs: Additional hyperparameters
        """
        super().__init__(
            l1_ratios=l1_ratios or self.DEFAULT_L1_RATIOS,
            n_alphas=n_alphas,
            cv_folds=cv_folds,
            max_iter=max_iter,
            tol=tol,
            fit_intercept=fit_intercept,
            normalize_features=normalize_features,
            **kwargs,
        )

        self._model: Optional[ElasticNetCV] = None
        self._scaler: Optional[StandardScaler] = None
        self._residual_std: float = 1.0

    @property
    def name(self) -> str:
        return "elastic_net"

    @property
    def version(self) -> str:
        return "1.0.0"

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "ElasticNetModel":
        """Fit Elastic Net with 2D cross-validation.

        Args:
            X: Feature DataFrame
            y: Target series
            sample_weight: Optional sample weights

        Returns:
            Self for chaining
        """
        self._feature_names = list(X.columns)

        # Convert to numpy
        X_arr = X.values.astype(np.float64)
        y_arr = y.values.astype(np.float64)

        # Handle missing values
        valid_mask = ~(np.isnan(X_arr).any(axis=1) | np.isnan(y_arr))
        X_arr = X_arr[valid_mask]
        y_arr = y_arr[valid_mask]

        if sample_weight is not None:
            sample_weight = sample_weight[valid_mask]

        # Standardize features
        if self.hyperparameters.get("normalize_features", True):
            self._scaler = StandardScaler()
            X_arr = self._scaler.fit_transform(X_arr)

        # Create time series CV
        cv = TimeSeriesCV(
            n_splits=self.hyperparameters.get("cv_folds", 5),
            min_train_size=len(X_arr) // 3,
        )

        # Fit ElasticNetCV with 2D grid search
        self._model = ElasticNetCV(
            l1_ratio=self.hyperparameters.get("l1_ratios", self.DEFAULT_L1_RATIOS),
            n_alphas=self.hyperparameters.get("n_alphas", 50),
            cv=cv,
            fit_intercept=self.hyperparameters.get("fit_intercept", True),
            max_iter=self.hyperparameters.get("max_iter", 10000),
            tol=self.hyperparameters.get("tol", 1e-4),
            selection="cyclic",
        )

        self._model.fit(X_arr, y_arr)

        # Compute residual std for uncertainty
        y_pred = self._model.predict(X_arr)
        residuals = y_arr - y_pred
        self._residual_std = np.std(residuals)

        self._is_fitted = True

        return self

    def predict(
        self,
        X: pd.DataFrame,
        return_uncertainty: bool = True,
    ) -> PredictionResult:
        """Generate predictions with uncertainty.

        Args:
            X: Feature DataFrame
            return_uncertainty: Whether to compute uncertainty

        Returns:
            PredictionResult with predictions and uncertainty
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        # Convert to numpy
        X_arr = X.values.astype(np.float64)

        # Handle missing values
        nan_mask = np.isnan(X_arr).any(axis=1)
        X_clean = np.nan_to_num(X_arr, nan=0)

        # Standardize
        if self._scaler is not None:
            X_clean = self._scaler.transform(X_clean)

        # Predict
        mu = self._model.predict(X_clean)

        # Set NaN predictions for rows with missing features
        mu[nan_mask] = np.nan

        # Uncertainty estimation
        if return_uncertainty:
            uncertainty = np.full_like(mu, self._residual_std)
            uncertainty[nan_mask] = np.nan

            ci_lower = mu - 1.96 * uncertainty
            ci_upper = mu + 1.96 * uncertainty
        else:
            uncertainty = np.zeros_like(mu)
            ci_lower = None
            ci_upper = None

        return PredictionResult(
            mu=mu,
            uncertainty=uncertainty,
            confidence_interval=(ci_lower, ci_upper) if ci_lower is not None else None,
        )

    def get_params(self) -> Dict[str, Any]:
        """Get fitted model parameters."""
        if not self.is_fitted:
            return {}

        params = {
            "coef": self._model.coef_,
            "intercept": self._model.intercept_,
            "best_alpha": self._model.alpha_,
            "best_l1_ratio": self._model.l1_ratio_,
            "residual_std": self._residual_std,
        }

        if self._scaler is not None:
            params["scaler_mean"] = self._scaler.mean_
            params["scaler_scale"] = self._scaler.scale_

        return params

    def set_params(self, params: Dict[str, Any]) -> None:
        """Set model parameters from artifact."""
        from sklearn.linear_model import ElasticNet

        # Create model with saved hyperparameters
        self._model = ElasticNet(
            alpha=params["best_alpha"],
            l1_ratio=params["best_l1_ratio"],
            fit_intercept=self.hyperparameters.get("fit_intercept", True),
        )

        # Set coefficients directly
        self._model.coef_ = params["coef"]
        self._model.intercept_ = params["intercept"]
        self._residual_std = params["residual_std"]

        # Restore scaler if present
        if "scaler_mean" in params:
            self._scaler = StandardScaler()
            self._scaler.mean_ = params["scaler_mean"]
            self._scaler.scale_ = params["scaler_scale"]
            self._scaler.var_ = params["scaler_scale"] ** 2
            self._scaler.n_features_in_ = len(params["scaler_mean"])

    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance from coefficients.

        Returns:
            Dictionary mapping feature names to importance
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted")

        importance = np.abs(self._model.coef_)

        if importance.sum() > 0:
            importance = importance / importance.sum()

        return dict(zip(self._feature_names, importance))

    def get_selected_features(self, threshold: float = 1e-6) -> List[str]:
        """Get features with non-zero coefficients.

        Args:
            threshold: Minimum absolute coefficient for selection

        Returns:
            List of selected feature names
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted")

        selected = []
        for name, coef in zip(self._feature_names, self._model.coef_):
            if abs(coef) > threshold:
                selected.append(name)

        return selected

    @property
    def sparsity(self) -> float:
        """Get model sparsity (fraction of zero coefficients)."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted")

        n_zero = np.sum(np.abs(self._model.coef_) < 1e-10)
        return n_zero / len(self._model.coef_)

    @property
    def best_alpha(self) -> float:
        """Get the selected alpha value."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted")
        return self._model.alpha_

    @property
    def best_l1_ratio(self) -> float:
        """Get the selected l1_ratio value."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted")
        return self._model.l1_ratio_

    def diagnostics(
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> DiagnosticMetrics:
        """Compute diagnostic metrics including sparsity info."""
        base_diagnostics = super().diagnostics(X, y)

        # Add sparsity-specific info
        base_diagnostics.feature_importance = self.get_feature_importance()

        return base_diagnostics
