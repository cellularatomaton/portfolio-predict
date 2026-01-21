"""
Ridge regression model for Portfolio Predict.

Implements Ridge regression with cross-validated alpha selection
and uncertainty estimation from residual standard deviation.
"""

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from engine.models.base import BaseModel, PredictionResult, TimeSeriesCV


class RidgeModel(BaseModel):
    """Ridge regression with automatic alpha tuning."""

    def __init__(
        self,
        alpha_grid_size: int = 50,
        alpha_min: float = 1e-4,
        alpha_max: float = 1e4,
        cv_folds: int = 5,
        fit_intercept: bool = True,
        normalize_features: bool = True,
        **kwargs: Any,
    ):
        """Initialize Ridge model.

        Args:
            alpha_grid_size: Number of alpha values to try
            alpha_min: Minimum alpha value
            alpha_max: Maximum alpha value
            cv_folds: Number of cross-validation folds
            fit_intercept: Whether to fit intercept
            normalize_features: Whether to standardize features
            **kwargs: Additional hyperparameters
        """
        super().__init__(
            alpha_grid_size=alpha_grid_size,
            alpha_min=alpha_min,
            alpha_max=alpha_max,
            cv_folds=cv_folds,
            fit_intercept=fit_intercept,
            normalize_features=normalize_features,
            **kwargs,
        )

        self._alphas = np.logspace(
            np.log10(alpha_min), np.log10(alpha_max), alpha_grid_size
        )
        self._model: Optional[RidgeCV] = None
        self._scaler: Optional[StandardScaler] = None
        self._residual_std: float = 1.0

    @property
    def name(self) -> str:
        return "ridge"

    @property
    def version(self) -> str:
        return "1.0.0"

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "RidgeModel":
        """Fit Ridge model with cross-validated alpha selection.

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

        # Fit RidgeCV
        self._model = RidgeCV(
            alphas=self._alphas,
            fit_intercept=self.hyperparameters.get("fit_intercept", True),
            cv=cv,
            scoring="neg_mean_squared_error",
        )

        self._model.fit(X_arr, y_arr, sample_weight=sample_weight)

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
            # Simple approach: use residual std
            # More sophisticated: leverage scores
            uncertainty = np.full_like(mu, self._residual_std)
            uncertainty[nan_mask] = np.nan

            # 95% confidence interval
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
            tickers=list(X.index) if isinstance(X.index, pd.Index) else None,
        )

    def get_params(self) -> Dict[str, Any]:
        """Get fitted model parameters."""
        if not self.is_fitted:
            return {}

        params = {
            "coef": self._model.coef_,
            "intercept": self._model.intercept_,
            "best_alpha": self._model.alpha_,
            "residual_std": self._residual_std,
        }

        if self._scaler is not None:
            params["scaler_mean"] = self._scaler.mean_
            params["scaler_scale"] = self._scaler.scale_

        return params

    def set_params(self, params: Dict[str, Any]) -> None:
        """Set model parameters from artifact."""
        from sklearn.linear_model import Ridge

        # Create model with saved alpha
        self._model = Ridge(
            alpha=params["best_alpha"],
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

        # Use absolute coefficient values as importance
        importance = np.abs(self._model.coef_)

        # Normalize
        if importance.sum() > 0:
            importance = importance / importance.sum()

        return dict(zip(self._feature_names, importance))

    @property
    def best_alpha(self) -> float:
        """Get the selected alpha value."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted")
        return self._model.alpha_

    @property
    def coefficients(self) -> Dict[str, float]:
        """Get model coefficients."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted")
        return dict(zip(self._feature_names, self._model.coef_))
