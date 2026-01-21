"""
Walk-forward backtesting framework for Portfolio Predict.

Implements expanding window walk-forward testing with proper
temporal ordering to prevent lookahead bias.
"""

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from engine.models.base import BaseModel, DiagnosticMetrics, PredictionResult


@dataclass
class BacktestConfig:
    """Configuration for walk-forward backtest."""

    min_train_days: int = 252  # Minimum training window
    test_days: int = 63  # Test window size (quarterly)
    step_days: int = 63  # Step between windows
    retrain_frequency: int = 1  # Retrain every N steps
    expanding: bool = True  # Expanding vs rolling window
    max_train_days: Optional[int] = None  # Max training window (for rolling)


@dataclass
class WindowResult:
    """Result for a single backtest window."""

    train_start: date
    train_end: date
    test_start: date
    test_end: date
    predictions: pd.DataFrame
    diagnostics: DiagnosticMetrics
    model_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BacktestResult:
    """Complete backtest results."""

    config: BacktestConfig
    windows: List[WindowResult]
    all_predictions: pd.DataFrame
    aggregate_metrics: Dict[str, float]
    model_name: str
    feature_names: List[str]

    def get_predictions_by_date(self) -> pd.DataFrame:
        """Get predictions indexed by date."""
        return self.all_predictions.sort_values(["date", "ticker"])

    def get_metrics_by_window(self) -> pd.DataFrame:
        """Get metrics for each window."""
        records = []
        for window in self.windows:
            records.append({
                "train_start": window.train_start,
                "train_end": window.train_end,
                "test_start": window.test_start,
                "test_end": window.test_end,
                "r2": window.diagnostics.r2_score,
                "ic": window.diagnostics.information_coefficient,
                "hit_rate": window.diagnostics.hit_rate,
            })
        return pd.DataFrame(records)


class WalkForwardBacktest:
    """Walk-forward backtesting with expanding windows."""

    def __init__(
        self,
        model: BaseModel,
        config: Optional[BacktestConfig] = None,
    ):
        """Initialize backtest.

        Args:
            model: Model to backtest
            config: Backtest configuration
        """
        self.model = model
        self.config = config or BacktestConfig()

    def run(
        self,
        features: pd.DataFrame,
        targets: pd.DataFrame,
        tickers: List[str],
    ) -> BacktestResult:
        """Run walk-forward backtest.

        Args:
            features: Feature DataFrame (wide format with date, ticker columns)
            targets: Target DataFrame with columns [date, ticker, target]
            tickers: List of tickers in universe

        Returns:
            BacktestResult with all predictions and metrics
        """
        # Merge features and targets
        data = self._prepare_data(features, targets)

        # Get date boundaries
        dates = sorted(data["date"].unique())

        # Generate windows
        windows = self._generate_windows(dates)

        if not windows:
            raise ValueError("No valid backtest windows could be generated")

        # Run backtest for each window
        window_results = []
        all_predictions = []

        for i, (train_start, train_end, test_start, test_end) in enumerate(windows):
            # Skip retraining if not needed
            should_retrain = i % self.config.retrain_frequency == 0

            if should_retrain:
                # Get training data
                train_data = data[
                    (data["date"] >= train_start) & (data["date"] <= train_end)
                ]

                # Apply max_train_days if rolling window
                if not self.config.expanding and self.config.max_train_days:
                    train_dates = sorted(train_data["date"].unique())
                    if len(train_dates) > self.config.max_train_days:
                        cutoff = train_dates[-self.config.max_train_days]
                        train_data = train_data[train_data["date"] >= cutoff]

                # Prepare X, y
                feature_cols = [
                    c for c in train_data.columns
                    if c not in ["date", "ticker", "target"]
                ]
                X_train = train_data[feature_cols]
                y_train = train_data["target"]

                # Fit model
                self.model.fit(X_train, y_train)

            # Get test data
            test_data = data[
                (data["date"] >= test_start) & (data["date"] <= test_end)
            ]

            if test_data.empty:
                continue

            # Prepare test features
            feature_cols = [
                c for c in test_data.columns
                if c not in ["date", "ticker", "target"]
            ]
            X_test = test_data[feature_cols]
            y_test = test_data["target"]

            # Generate predictions
            pred_result = self.model.predict(X_test)

            # Compute diagnostics
            diagnostics = self.model.diagnostics(X_test, y_test)

            # Build predictions DataFrame
            pred_df = test_data[["date", "ticker"]].copy()
            pred_df["predicted"] = pred_result.mu
            pred_df["actual"] = y_test.values
            pred_df["uncertainty"] = pred_result.uncertainty

            all_predictions.append(pred_df)

            # Store window result
            window_result = WindowResult(
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                predictions=pred_df,
                diagnostics=diagnostics,
                model_params=self.model.get_params() if should_retrain else {},
            )
            window_results.append(window_result)

        # Combine all predictions
        all_pred_df = pd.concat(all_predictions, ignore_index=True)

        # Compute aggregate metrics
        aggregate_metrics = self._compute_aggregate_metrics(all_pred_df, window_results)

        return BacktestResult(
            config=self.config,
            windows=window_results,
            all_predictions=all_pred_df,
            aggregate_metrics=aggregate_metrics,
            model_name=self.model.name,
            feature_names=self.model._feature_names,
        )

    def _prepare_data(
        self,
        features: pd.DataFrame,
        targets: pd.DataFrame,
    ) -> pd.DataFrame:
        """Prepare and merge features with targets.

        Args:
            features: Feature DataFrame
            targets: Target DataFrame

        Returns:
            Merged DataFrame
        """
        # Ensure date types
        features = features.copy()
        targets = targets.copy()

        if features["date"].dtype == "object":
            features["date"] = pd.to_datetime(features["date"]).dt.date
        if targets["date"].dtype == "object":
            targets["date"] = pd.to_datetime(targets["date"]).dt.date

        # Merge
        data = features.merge(
            targets[["date", "ticker", "target"]],
            on=["date", "ticker"],
            how="inner",
        )

        # Drop rows with missing target
        data = data.dropna(subset=["target"])

        return data

    def _generate_windows(
        self,
        dates: List[date],
    ) -> List[Tuple[date, date, date, date]]:
        """Generate train/test windows.

        Args:
            dates: Sorted list of available dates

        Returns:
            List of (train_start, train_end, test_start, test_end) tuples
        """
        windows = []
        n_dates = len(dates)

        if n_dates < self.config.min_train_days + self.config.test_days:
            return windows

        # Calculate number of windows
        available_for_test = n_dates - self.config.min_train_days
        n_windows = available_for_test // self.config.step_days

        for i in range(n_windows):
            train_end_idx = self.config.min_train_days + i * self.config.step_days - 1
            test_start_idx = train_end_idx + 1
            test_end_idx = min(test_start_idx + self.config.test_days - 1, n_dates - 1)

            if test_start_idx >= n_dates:
                break

            train_start = dates[0]
            train_end = dates[train_end_idx]
            test_start = dates[test_start_idx]
            test_end = dates[test_end_idx]

            windows.append((train_start, train_end, test_start, test_end))

        return windows

    def _compute_aggregate_metrics(
        self,
        predictions: pd.DataFrame,
        window_results: List[WindowResult],
    ) -> Dict[str, float]:
        """Compute aggregate metrics across all windows.

        Args:
            predictions: All predictions DataFrame
            window_results: List of window results

        Returns:
            Dictionary of aggregate metrics
        """
        from scipy import stats as scipy_stats
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

        y_true = predictions["actual"].values
        y_pred = predictions["predicted"].values

        # Filter valid predictions
        valid = ~(np.isnan(y_true) | np.isnan(y_pred))
        y_true = y_true[valid]
        y_pred = y_pred[valid]

        if len(y_true) == 0:
            return {}

        # Basic metrics
        r2 = r2_score(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)

        # Information coefficient
        ic, _ = scipy_stats.spearmanr(y_true, y_pred)

        # Hit rate
        hit_rate = np.mean(np.sign(y_true) == np.sign(y_pred))

        # Average per-window metrics
        avg_ic = np.mean([w.diagnostics.information_coefficient for w in window_results])
        avg_hit_rate = np.mean([w.diagnostics.hit_rate for w in window_results])

        return {
            "r2_score": float(r2),
            "mse": float(mse),
            "rmse": float(rmse),
            "mae": float(mae),
            "information_coefficient": float(ic) if not np.isnan(ic) else 0.0,
            "hit_rate": float(hit_rate),
            "avg_window_ic": float(avg_ic),
            "avg_window_hit_rate": float(avg_hit_rate),
            "n_windows": len(window_results),
            "n_predictions": len(y_true),
        }
