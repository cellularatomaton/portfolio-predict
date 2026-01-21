"""
Feature engineering pipeline with leakage prevention.

Provides the core infrastructure for computing features with
strict point-in-time semantics to prevent lookahead bias.
"""

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd


class LeakageGuard:
    """Enforces point-in-time semantics for feature computation.

    Prevents lookahead bias by ensuring features only use data
    available at the as-of date, with configurable lag.
    """

    def __init__(self, lag_days: int = 1):
        """Initialize leakage guard.

        Args:
            lag_days: Number of days to lag data (default 1 for T+1 publication)
        """
        self.lag_days = lag_days
        self._violations: List[str] = []

    def get_cutoff_date(self, as_of_date: date) -> date:
        """Get the latest date data can be used for a given as-of date.

        Args:
            as_of_date: Date for which features are computed

        Returns:
            Latest usable data date
        """
        return as_of_date - timedelta(days=self.lag_days)

    def filter_data(
        self,
        df: pd.DataFrame,
        as_of_date: date,
        date_column: str = "date",
    ) -> pd.DataFrame:
        """Filter DataFrame to only include data available at as-of date.

        Args:
            df: DataFrame with date column
            as_of_date: As-of date for filtering
            date_column: Name of date column

        Returns:
            Filtered DataFrame
        """
        cutoff = self.get_cutoff_date(as_of_date)

        # Convert date column if needed
        df = df.copy()
        if df[date_column].dtype == "object":
            df[date_column] = pd.to_datetime(df[date_column]).dt.date

        return df[df[date_column] <= cutoff]

    def validate_feature(
        self,
        feature_name: str,
        feature_dates: pd.Series,
        as_of_date: date,
    ) -> bool:
        """Validate that a feature doesn't use future data.

        Args:
            feature_name: Name of the feature
            feature_dates: Dates used to compute the feature
            as_of_date: As-of date

        Returns:
            True if valid, False if leakage detected
        """
        cutoff = self.get_cutoff_date(as_of_date)
        max_date = feature_dates.max()

        if isinstance(max_date, pd.Timestamp):
            max_date = max_date.date()

        if max_date > cutoff:
            self._violations.append(
                f"Leakage in {feature_name}: used data from {max_date}, "
                f"cutoff was {cutoff}"
            )
            return False

        return True

    def get_violations(self) -> List[str]:
        """Get list of detected leakage violations."""
        return self._violations.copy()

    def clear_violations(self) -> None:
        """Clear recorded violations."""
        self._violations.clear()


@dataclass
class FeatureDefinition:
    """Definition of a feature computation."""

    name: str
    compute_fn: Callable[[pd.DataFrame, date], pd.Series]
    required_columns: List[str]
    window_days: int = 0
    description: str = ""


@dataclass
class FeatureSet:
    """Collection of computed features."""

    features: pd.DataFrame
    as_of_date: date
    tickers: List[str]
    feature_names: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_features(self) -> int:
        """Number of features."""
        return len(self.feature_names)

    @property
    def n_observations(self) -> int:
        """Number of observations (ticker-date pairs)."""
        return len(self.features)

    def to_wide(self) -> pd.DataFrame:
        """Convert to wide format with features as columns."""
        if "feature_name" in self.features.columns:
            return self.features.pivot(
                index=["date", "ticker"],
                columns="feature_name",
                values="value",
            ).reset_index()
        return self.features

    def to_long(self) -> pd.DataFrame:
        """Convert to long format."""
        if "feature_name" not in self.features.columns:
            # Already wide, melt it
            id_vars = ["date", "ticker"]
            value_vars = [c for c in self.features.columns if c not in id_vars]
            return self.features.melt(
                id_vars=id_vars,
                value_vars=value_vars,
                var_name="feature_name",
                value_name="value",
            )
        return self.features


class FeatureEngineer:
    """Orchestrates feature engineering with leakage prevention."""

    def __init__(
        self,
        leakage_guard: Optional[LeakageGuard] = None,
    ):
        """Initialize feature engineer.

        Args:
            leakage_guard: Leakage guard instance (default creates one with 1-day lag)
        """
        self.leakage_guard = leakage_guard or LeakageGuard(lag_days=1)
        self._feature_registry: Dict[str, FeatureDefinition] = {}

    def register_feature(
        self,
        name: str,
        compute_fn: Callable[[pd.DataFrame, date], pd.Series],
        required_columns: List[str],
        window_days: int = 0,
        description: str = "",
    ) -> None:
        """Register a feature computation.

        Args:
            name: Feature name
            compute_fn: Function to compute feature
            required_columns: Required input columns
            window_days: Lookback window in days
            description: Feature description
        """
        self._feature_registry[name] = FeatureDefinition(
            name=name,
            compute_fn=compute_fn,
            required_columns=required_columns,
            window_days=window_days,
            description=description,
        )

    def compute_features(
        self,
        price_data: pd.DataFrame,
        polymarket_data: Optional[pd.DataFrame],
        tickers: List[str],
        as_of_date: date,
        feature_names: Optional[List[str]] = None,
    ) -> FeatureSet:
        """Compute features for given date.

        Args:
            price_data: Price data DataFrame
            polymarket_data: Polymarket data DataFrame (optional)
            tickers: List of tickers
            as_of_date: As-of date for computation
            feature_names: Specific features to compute (None for all)

        Returns:
            FeatureSet with computed features
        """
        # Apply leakage guard to data
        filtered_prices = self.leakage_guard.filter_data(price_data, as_of_date)

        if polymarket_data is not None and not polymarket_data.empty:
            filtered_pm = self.leakage_guard.filter_data(
                polymarket_data, as_of_date, date_column="timestamp"
            )
        else:
            filtered_pm = pd.DataFrame()

        # Determine which features to compute
        if feature_names is None:
            feature_names = list(self._feature_registry.keys())

        # Compute each feature
        feature_records = []

        for ticker in tickers:
            ticker_prices = filtered_prices[filtered_prices["ticker"] == ticker]

            for feat_name in feature_names:
                if feat_name not in self._feature_registry:
                    continue

                feat_def = self._feature_registry[feat_name]

                try:
                    # Prepare input data
                    input_data = ticker_prices.copy()

                    # Add Polymarket data if needed and available
                    if "pm_" in feat_name and not filtered_pm.empty:
                        input_data = self._merge_polymarket_data(
                            input_data, filtered_pm, ticker
                        )

                    # Compute feature
                    value = feat_def.compute_fn(input_data, as_of_date)

                    # Handle Series or scalar
                    if isinstance(value, pd.Series):
                        value = value.iloc[-1] if len(value) > 0 else np.nan
                    elif isinstance(value, np.ndarray):
                        value = value[-1] if len(value) > 0 else np.nan

                    feature_records.append(
                        {
                            "date": as_of_date,
                            "ticker": ticker,
                            "feature_name": feat_name,
                            "value": float(value) if pd.notna(value) else np.nan,
                        }
                    )

                except Exception as e:
                    # Log warning and continue
                    feature_records.append(
                        {
                            "date": as_of_date,
                            "ticker": ticker,
                            "feature_name": feat_name,
                            "value": np.nan,
                        }
                    )

        features_df = pd.DataFrame(feature_records)

        return FeatureSet(
            features=features_df,
            as_of_date=as_of_date,
            tickers=tickers,
            feature_names=feature_names,
            metadata={
                "leakage_violations": self.leakage_guard.get_violations(),
            },
        )

    def compute_features_range(
        self,
        price_data: pd.DataFrame,
        polymarket_data: Optional[pd.DataFrame],
        tickers: List[str],
        start_date: date,
        end_date: date,
        feature_names: Optional[List[str]] = None,
    ) -> FeatureSet:
        """Compute features for a date range.

        Args:
            price_data: Price data DataFrame
            polymarket_data: Polymarket data DataFrame (optional)
            tickers: List of tickers
            start_date: Start date
            end_date: End date
            feature_names: Specific features to compute (None for all)

        Returns:
            FeatureSet with all computed features
        """
        # Get unique dates in price data
        all_dates = pd.to_datetime(price_data["date"]).dt.date.unique()
        dates = sorted([d for d in all_dates if start_date <= d <= end_date])

        all_features = []

        for as_of_date in dates:
            feature_set = self.compute_features(
                price_data=price_data,
                polymarket_data=polymarket_data,
                tickers=tickers,
                as_of_date=as_of_date,
                feature_names=feature_names,
            )
            all_features.append(feature_set.features)

        if not all_features:
            return FeatureSet(
                features=pd.DataFrame(),
                as_of_date=end_date,
                tickers=tickers,
                feature_names=feature_names or [],
            )

        combined = pd.concat(all_features, ignore_index=True)

        return FeatureSet(
            features=combined,
            as_of_date=end_date,
            tickers=tickers,
            feature_names=feature_names or list(self._feature_registry.keys()),
        )

    def _merge_polymarket_data(
        self,
        price_data: pd.DataFrame,
        polymarket_data: pd.DataFrame,
        ticker: str,
    ) -> pd.DataFrame:
        """Merge Polymarket data with price data.

        Args:
            price_data: Price data for a ticker
            polymarket_data: Polymarket data
            ticker: Ticker symbol for context

        Returns:
            Merged DataFrame
        """
        # For now, just add the Polymarket columns
        # Real implementation would use mapping to align markets to tickers
        pm_daily = (
            polymarket_data.groupby(pd.to_datetime(polymarket_data["timestamp"]).dt.date)
            .agg({"price": "last", "volume": "sum"})
            .reset_index()
        )
        pm_daily.columns = ["date", "pm_price", "pm_volume"]

        merged = price_data.merge(pm_daily, on="date", how="left")
        return merged

    def get_feature_info(self) -> Dict[str, Dict[str, Any]]:
        """Get information about registered features.

        Returns:
            Dictionary mapping feature name to info
        """
        return {
            name: {
                "required_columns": feat.required_columns,
                "window_days": feat.window_days,
                "description": feat.description,
            }
            for name, feat in self._feature_registry.items()
        }


def create_rolling_feature(
    column: str,
    window: int,
    func: str = "mean",
    min_periods: Optional[int] = None,
) -> Callable[[pd.DataFrame, date], pd.Series]:
    """Create a rolling window feature function.

    Args:
        column: Column to compute on
        window: Rolling window size
        func: Aggregation function ('mean', 'std', 'max', 'min', etc.)
        min_periods: Minimum periods for valid result

    Returns:
        Feature computation function
    """
    min_periods = min_periods or window // 2

    def compute(df: pd.DataFrame, as_of_date: date) -> pd.Series:
        if column not in df.columns:
            return pd.Series([np.nan])

        series = df.set_index("date")[column].sort_index()
        rolled = series.rolling(window=window, min_periods=min_periods)

        if func == "mean":
            return rolled.mean()
        elif func == "std":
            return rolled.std()
        elif func == "max":
            return rolled.max()
        elif func == "min":
            return rolled.min()
        elif func == "sum":
            return rolled.sum()
        else:
            return getattr(rolled, func)()

    return compute


def create_return_feature(
    price_column: str = "adj_close",
    periods: int = 1,
    log_return: bool = True,
) -> Callable[[pd.DataFrame, date], pd.Series]:
    """Create a return feature function.

    Args:
        price_column: Price column to use
        periods: Number of periods for return calculation
        log_return: Use log returns if True

    Returns:
        Feature computation function
    """

    def compute(df: pd.DataFrame, as_of_date: date) -> pd.Series:
        if price_column not in df.columns:
            return pd.Series([np.nan])

        series = df.set_index("date")[price_column].sort_index()

        if log_return:
            return np.log(series / series.shift(periods))
        else:
            return series.pct_change(periods)

    return compute
