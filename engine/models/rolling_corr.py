"""
Rolling correlation model for Portfolio Predict.

Implements a simple baseline model using exponentially-weighted
rolling correlation between Polymarket signals and returns.
"""

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from engine.models.base import BaseModel, PredictionResult


class RollingCorrelationModel(BaseModel):
    """Rolling correlation baseline model."""

    def __init__(
        self,
        halflife: int = 20,
        min_periods: int = 10,
        signal_column: str = "pm_delta_weekly",
        **kwargs: Any,
    ):
        """Initialize rolling correlation model.

        Args:
            halflife: Exponential weighting halflife in days
            min_periods: Minimum periods for valid correlation
            signal_column: Column to use as Polymarket signal
            **kwargs: Additional hyperparameters
        """
        super().__init__(
            halflife=halflife,
            min_periods=min_periods,
            signal_column=signal_column,
            **kwargs,
        )

        self._correlations: Dict[str, float] = {}
        self._signal_means: Dict[str, float] = {}
        self._signal_stds: Dict[str, float] = {}
        self._residual_std: float = 1.0

    @property
    def name(self) -> str:
        return "rolling_corr"

    @property
    def version(self) -> str:
        return "1.0.0"

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "RollingCorrelationModel":
        """Fit rolling correlation model.

        Computes exponentially-weighted correlation between
        the signal and returns for each ticker.

        Args:
            X: Feature DataFrame (must include signal_column and ticker)
            y: Target series (returns)
            sample_weight: Optional sample weights (unused)

        Returns:
            Self for chaining
        """
        self._feature_names = list(X.columns)

        signal_col = self.hyperparameters.get("signal_column", "pm_delta_weekly")
        halflife = self.hyperparameters.get("halflife", 20)
        min_periods = self.hyperparameters.get("min_periods", 10)

        # Check if signal column exists
        if signal_col not in X.columns:
            raise ValueError(f"Signal column '{signal_col}' not found in features")

        # Compute correlation per ticker if ticker column exists
        if "ticker" in X.columns:
            tickers = X["ticker"].unique()

            for ticker in tickers:
                mask = X["ticker"] == ticker
                signal = X.loc[mask, signal_col].values
                returns = y.loc[mask].values

                # Compute EWM correlation
                corr = self._ewm_correlation(signal, returns, halflife, min_periods)
                self._correlations[ticker] = corr

                # Store signal statistics for prediction
                valid_signal = signal[~np.isnan(signal)]
                if len(valid_signal) > 0:
                    self._signal_means[ticker] = np.mean(valid_signal)
                    self._signal_stds[ticker] = np.std(valid_signal)
                else:
                    self._signal_means[ticker] = 0
                    self._signal_stds[ticker] = 1
        else:
            # Single time series
            signal = X[signal_col].values
            returns = y.values

            corr = self._ewm_correlation(signal, returns, halflife, min_periods)
            self._correlations["_all"] = corr

            valid_signal = signal[~np.isnan(signal)]
            self._signal_means["_all"] = np.mean(valid_signal) if len(valid_signal) > 0 else 0
            self._signal_stds["_all"] = np.std(valid_signal) if len(valid_signal) > 0 else 1

        # Compute residual std
        predictions = self._compute_predictions(X, y.index)
        residuals = y.values - predictions
        valid_residuals = residuals[~np.isnan(residuals)]
        self._residual_std = np.std(valid_residuals) if len(valid_residuals) > 0 else 1.0

        self._is_fitted = True

        return self

    def _ewm_correlation(
        self,
        x: np.ndarray,
        y: np.ndarray,
        halflife: int,
        min_periods: int,
    ) -> float:
        """Compute exponentially-weighted correlation.

        Args:
            x: First series
            y: Second series
            halflife: EWM halflife
            min_periods: Minimum periods

        Returns:
            EWM correlation
        """
        # Convert to pandas for EWM
        x_series = pd.Series(x)
        y_series = pd.Series(y)

        # Compute EWM statistics
        ewm_x = x_series.ewm(halflife=halflife, min_periods=min_periods)
        ewm_y = y_series.ewm(halflife=halflife, min_periods=min_periods)

        mean_x = ewm_x.mean()
        mean_y = ewm_y.mean()
        std_x = ewm_x.std()
        std_y = ewm_y.std()

        # Compute covariance
        xy = x_series * y_series
        ewm_xy = xy.ewm(halflife=halflife, min_periods=min_periods).mean()
        cov = ewm_xy - mean_x * mean_y

        # Correlation
        corr = cov / (std_x * std_y)

        # Return last valid correlation
        valid_corr = corr.dropna()
        if len(valid_corr) > 0:
            return valid_corr.iloc[-1]
        return 0.0

    def _compute_predictions(
        self,
        X: pd.DataFrame,
        index: pd.Index,
    ) -> np.ndarray:
        """Compute predictions for given features.

        Args:
            X: Feature DataFrame
            index: Index for alignment

        Returns:
            Prediction array
        """
        signal_col = self.hyperparameters.get("signal_column", "pm_delta_weekly")
        predictions = np.zeros(len(X))

        if "ticker" in X.columns:
            for i, (_, row) in enumerate(X.iterrows()):
                ticker = row["ticker"]
                signal = row[signal_col]

                corr = self._correlations.get(ticker, 0)
                mean = self._signal_means.get(ticker, 0)
                std = self._signal_stds.get(ticker, 1)

                if pd.isna(signal) or std == 0:
                    predictions[i] = np.nan
                else:
                    # Normalize signal and scale by correlation
                    z_signal = (signal - mean) / std
                    predictions[i] = corr * z_signal * self._residual_std
        else:
            corr = self._correlations.get("_all", 0)
            mean = self._signal_means.get("_all", 0)
            std = self._signal_stds.get("_all", 1)

            signal = X[signal_col].values
            z_signal = (signal - mean) / std
            predictions = corr * z_signal * self._residual_std

        return predictions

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
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        mu = self._compute_predictions(X, X.index)

        if return_uncertainty:
            uncertainty = np.full_like(mu, self._residual_std, dtype=float)
            uncertainty[np.isnan(mu)] = np.nan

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

        return {
            "correlations": self._correlations,
            "signal_means": self._signal_means,
            "signal_stds": self._signal_stds,
            "residual_std": self._residual_std,
        }

    def set_params(self, params: Dict[str, Any]) -> None:
        """Set model parameters from artifact."""
        self._correlations = params["correlations"]
        self._signal_means = params["signal_means"]
        self._signal_stds = params["signal_stds"]
        self._residual_std = params["residual_std"]

    @property
    def correlations(self) -> Dict[str, float]:
        """Get fitted correlations."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted")
        return self._correlations.copy()
