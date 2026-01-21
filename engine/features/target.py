"""
Target variable construction for Portfolio Predict.

Builds forward return targets with proper handling of
missing future data and alignment with market close dates.
"""

from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


class TargetBuilder:
    """Constructs forward return targets for model training."""

    def __init__(
        self,
        horizon_days: int = 60,
        use_log_returns: bool = True,
        price_column: str = "adj_close",
    ):
        """Initialize target builder.

        Args:
            horizon_days: Forward return horizon in trading days
            use_log_returns: Use log returns if True, simple returns if False
            price_column: Price column to use
        """
        self.horizon_days = horizon_days
        self.use_log_returns = use_log_returns
        self.price_column = price_column

    def compute_targets(
        self,
        prices: pd.DataFrame,
        as_of_dates: Optional[List[date]] = None,
        tickers: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Compute forward return targets.

        Args:
            prices: Price data DataFrame with [ticker, date, adj_close, ...]
            as_of_dates: Specific dates to compute targets for (None for all)
            tickers: Specific tickers (None for all)

        Returns:
            DataFrame with columns [date, ticker, target, target_date]
        """
        prices = prices.copy()

        # Ensure date column is proper type
        if prices["date"].dtype == "object":
            prices["date"] = pd.to_datetime(prices["date"]).dt.date

        # Get tickers
        if tickers is None:
            tickers = prices["ticker"].unique().tolist()

        records = []

        for ticker in tickers:
            ticker_data = prices[prices["ticker"] == ticker].sort_values("date")

            if ticker_data.empty:
                continue

            ticker_records = self._compute_ticker_targets(ticker_data, as_of_dates)
            records.extend(ticker_records)

        if not records:
            return pd.DataFrame(columns=["date", "ticker", "target", "target_date"])

        df = pd.DataFrame(records)
        return df.sort_values(["date", "ticker"]).reset_index(drop=True)

    def _compute_ticker_targets(
        self,
        data: pd.DataFrame,
        as_of_dates: Optional[List[date]] = None,
    ) -> List[Dict]:
        """Compute targets for a single ticker.

        Args:
            data: Price data for one ticker (sorted by date)
            as_of_dates: Specific dates to compute targets for

        Returns:
            List of target records
        """
        records = []

        ticker = data["ticker"].iloc[0]
        dates = data["date"].values
        prices = data[self.price_column].values
        n = len(dates)

        # Create date to index mapping
        date_to_idx = {d: i for i, d in enumerate(dates)}

        # Determine which dates to compute
        if as_of_dates:
            compute_dates = [d for d in as_of_dates if d in date_to_idx]
        else:
            # All dates except last horizon_days
            compute_dates = dates[:-self.horizon_days] if n > self.horizon_days else []

        for as_of in compute_dates:
            idx = date_to_idx[as_of]

            # Find target date (horizon_days forward in trading days)
            target_idx = idx + self.horizon_days

            if target_idx >= n:
                # Not enough future data
                continue

            # Get prices
            p0 = prices[idx]
            p1 = prices[target_idx]

            if pd.isna(p0) or pd.isna(p1) or p0 <= 0 or p1 <= 0:
                continue

            # Compute return
            if self.use_log_returns:
                target = np.log(p1 / p0)
            else:
                target = (p1 - p0) / p0

            records.append({
                "date": as_of if isinstance(as_of, date) else pd.Timestamp(as_of).date(),
                "ticker": ticker,
                "target": target,
                "target_date": dates[target_idx] if isinstance(dates[target_idx], date)
                              else pd.Timestamp(dates[target_idx]).date(),
            })

        return records

    def get_train_test_split(
        self,
        targets: pd.DataFrame,
        test_start: date,
        min_train_samples: int = 100,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split targets into train and test sets.

        Args:
            targets: Target DataFrame
            test_start: First date of test period
            min_train_samples: Minimum training samples required

        Returns:
            Tuple of (train_df, test_df)
        """
        train = targets[targets["date"] < test_start]
        test = targets[targets["date"] >= test_start]

        if len(train) < min_train_samples:
            raise ValueError(
                f"Insufficient training samples: {len(train)} < {min_train_samples}"
            )

        return train, test

    def get_expanding_windows(
        self,
        targets: pd.DataFrame,
        min_train_days: int = 252,
        test_days: int = 63,
        step_days: int = 63,
    ) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
        """Generate expanding window train/test splits.

        Args:
            targets: Target DataFrame
            min_train_days: Minimum training window in days
            test_days: Test window size in days
            step_days: Step size between windows

        Returns:
            List of (train_df, test_df) tuples
        """
        dates = sorted(targets["date"].unique())

        if len(dates) < min_train_days + test_days:
            raise ValueError("Insufficient data for expanding windows")

        windows = []
        train_end_idx = min_train_days - 1

        while train_end_idx + test_days < len(dates):
            train_end = dates[train_end_idx]
            test_start = dates[train_end_idx + 1]
            test_end_idx = min(train_end_idx + test_days, len(dates) - 1)
            test_end = dates[test_end_idx]

            train = targets[targets["date"] <= train_end]
            test = targets[
                (targets["date"] >= test_start) & (targets["date"] <= test_end)
            ]

            if not train.empty and not test.empty:
                windows.append((train, test))

            train_end_idx += step_days

        return windows

    def align_features_targets(
        self,
        features: pd.DataFrame,
        targets: pd.DataFrame,
    ) -> pd.DataFrame:
        """Align features with targets.

        Args:
            features: Feature DataFrame (wide format)
            targets: Target DataFrame

        Returns:
            Combined DataFrame with features and targets
        """
        # Ensure both have proper date types
        features = features.copy()
        targets = targets.copy()

        if "date" in features.columns and features["date"].dtype == "object":
            features["date"] = pd.to_datetime(features["date"]).dt.date
        if targets["date"].dtype == "object":
            targets["date"] = pd.to_datetime(targets["date"]).dt.date

        # Merge on date and ticker
        merged = features.merge(
            targets[["date", "ticker", "target"]],
            on=["date", "ticker"],
            how="inner",
        )

        # Drop rows with missing target
        merged = merged.dropna(subset=["target"])

        return merged

    def compute_target_statistics(
        self,
        targets: pd.DataFrame,
    ) -> Dict[str, float]:
        """Compute target distribution statistics.

        Args:
            targets: Target DataFrame

        Returns:
            Dictionary of statistics
        """
        values = targets["target"].dropna()

        return {
            "count": len(values),
            "mean": values.mean(),
            "std": values.std(),
            "min": values.min(),
            "max": values.max(),
            "median": values.median(),
            "skew": values.skew(),
            "kurtosis": values.kurtosis(),
            "pct_positive": (values > 0).mean(),
        }

    def winsorize_targets(
        self,
        targets: pd.DataFrame,
        lower_pct: float = 0.01,
        upper_pct: float = 0.99,
    ) -> pd.DataFrame:
        """Winsorize extreme target values.

        Args:
            targets: Target DataFrame
            lower_pct: Lower percentile cutoff
            upper_pct: Upper percentile cutoff

        Returns:
            DataFrame with winsorized targets
        """
        targets = targets.copy()

        lower = targets["target"].quantile(lower_pct)
        upper = targets["target"].quantile(upper_pct)

        targets["target"] = targets["target"].clip(lower=lower, upper=upper)

        return targets
