"""
Instrument feature extraction for Portfolio Predict.

Computes features from price data including momentum, volatility,
drawdown, and regime indicators.
"""

from datetime import date, timedelta
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


class InstrumentFeatures:
    """Feature extraction from instrument price data."""

    # Feature definitions with windows
    FEATURE_SPECS = {
        "inst_momentum_1m": {"window": 21, "description": "1-month log return"},
        "inst_momentum_3m": {"window": 63, "description": "3-month log return"},
        "inst_momentum_6m": {"window": 126, "description": "6-month log return"},
        "inst_momentum_12m": {"window": 252, "description": "12-month log return"},
        "inst_vol_21d": {"window": 21, "description": "21-day realized volatility"},
        "inst_vol_63d": {"window": 63, "description": "63-day realized volatility"},
        "inst_vol_regime": {"window": 126, "description": "Vol regime (21d/126d ratio)"},
        "inst_drawdown": {"window": 252, "description": "Drawdown from 252-day high"},
        "inst_rsi": {"window": 14, "description": "14-day relative strength index"},
        "inst_ma_ratio_50": {"window": 50, "description": "Price/50-day MA ratio"},
        "inst_ma_ratio_200": {"window": 200, "description": "Price/200-day MA ratio"},
        "inst_skew": {"window": 63, "description": "63-day return skewness"},
    }

    def __init__(
        self,
        lag_days: int = 1,
        price_column: str = "adj_close",
    ):
        """Initialize instrument features.

        Args:
            lag_days: Days to lag data for leakage prevention
            price_column: Column to use for prices
        """
        self.lag_days = lag_days
        self.price_column = price_column

    def compute_features(
        self,
        prices: pd.DataFrame,
        as_of_date: date,
        tickers: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Compute all instrument features.

        Args:
            prices: DataFrame with columns [ticker, date, open, high, low, close, adj_close, volume]
            as_of_date: As-of date for computation
            tickers: Optional list of tickers to compute

        Returns:
            DataFrame with computed features
        """
        # Apply lag
        cutoff = as_of_date - timedelta(days=self.lag_days)

        # Filter data
        prices = prices.copy()
        if prices["date"].dtype == "object":
            prices["date"] = pd.to_datetime(prices["date"]).dt.date

        filtered = prices[prices["date"] <= cutoff]

        if filtered.empty:
            return pd.DataFrame()

        # Get tickers to process
        if tickers is None:
            tickers = filtered["ticker"].unique().tolist()

        records = []

        for ticker in tickers:
            ticker_data = filtered[filtered["ticker"] == ticker].sort_values("date")

            if ticker_data.empty:
                continue

            # Compute features
            features = self._compute_ticker_features(ticker_data)
            features["ticker"] = ticker
            features["date"] = as_of_date

            records.append(features)

        if not records:
            return pd.DataFrame()

        return pd.DataFrame(records)

    def _compute_ticker_features(self, data: pd.DataFrame) -> Dict[str, float]:
        """Compute features for a single ticker.

        Args:
            data: Price data for one ticker

        Returns:
            Dictionary of feature values
        """
        features = {}

        # Get price series
        prices = data[self.price_column].values
        n = len(prices)

        if n < 2:
            return {k: np.nan for k in self.FEATURE_SPECS.keys()}

        # Log returns
        log_returns = np.diff(np.log(prices))

        # inst_momentum_1m: 21-day log return
        if n >= 21:
            features["inst_momentum_1m"] = np.log(prices[-1] / prices[-21])
        else:
            features["inst_momentum_1m"] = np.nan

        # inst_momentum_3m: 63-day log return
        if n >= 63:
            features["inst_momentum_3m"] = np.log(prices[-1] / prices[-63])
        else:
            features["inst_momentum_3m"] = np.nan

        # inst_momentum_6m: 126-day log return
        if n >= 126:
            features["inst_momentum_6m"] = np.log(prices[-1] / prices[-126])
        else:
            features["inst_momentum_6m"] = np.nan

        # inst_momentum_12m: 252-day log return
        if n >= 252:
            features["inst_momentum_12m"] = np.log(prices[-1] / prices[-252])
        else:
            features["inst_momentum_12m"] = np.nan

        # inst_vol_21d: 21-day realized volatility (annualized)
        if n >= 21:
            features["inst_vol_21d"] = np.std(log_returns[-21:]) * np.sqrt(252)
        else:
            features["inst_vol_21d"] = np.nan

        # inst_vol_63d: 63-day realized volatility (annualized)
        if n >= 63:
            features["inst_vol_63d"] = np.std(log_returns[-63:]) * np.sqrt(252)
        else:
            features["inst_vol_63d"] = np.nan

        # inst_vol_regime: Volatility regime (21d/126d)
        if n >= 126:
            vol_21 = np.std(log_returns[-21:])
            vol_126 = np.std(log_returns[-126:])
            if vol_126 > 0:
                features["inst_vol_regime"] = vol_21 / vol_126
            else:
                features["inst_vol_regime"] = 1.0
        else:
            features["inst_vol_regime"] = np.nan

        # inst_drawdown: Drawdown from 252-day high
        if n >= 252:
            max_price = np.max(prices[-252:])
            features["inst_drawdown"] = (prices[-1] - max_price) / max_price
        elif n >= 21:
            max_price = np.max(prices)
            features["inst_drawdown"] = (prices[-1] - max_price) / max_price
        else:
            features["inst_drawdown"] = np.nan

        # inst_rsi: 14-day RSI
        if n >= 15:
            features["inst_rsi"] = self._compute_rsi(prices, 14)
        else:
            features["inst_rsi"] = np.nan

        # inst_ma_ratio_50: Price / 50-day MA
        if n >= 50:
            ma_50 = np.mean(prices[-50:])
            features["inst_ma_ratio_50"] = prices[-1] / ma_50 - 1
        else:
            features["inst_ma_ratio_50"] = np.nan

        # inst_ma_ratio_200: Price / 200-day MA
        if n >= 200:
            ma_200 = np.mean(prices[-200:])
            features["inst_ma_ratio_200"] = prices[-1] / ma_200 - 1
        else:
            features["inst_ma_ratio_200"] = np.nan

        # inst_skew: 63-day return skewness
        if n >= 63:
            from scipy import stats as scipy_stats
            features["inst_skew"] = scipy_stats.skew(log_returns[-63:])
        else:
            features["inst_skew"] = np.nan

        return features

    def _compute_rsi(self, prices: np.ndarray, period: int = 14) -> float:
        """Compute Relative Strength Index.

        Args:
            prices: Price array
            period: RSI period

        Returns:
            RSI value (0-100)
        """
        deltas = np.diff(prices[-period - 1:])

        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)

        avg_gain = np.mean(gains)
        avg_loss = np.mean(losses)

        if avg_loss == 0:
            return 100.0

        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))

        return rsi

    def compute_features_batch(
        self,
        prices: pd.DataFrame,
        start_date: date,
        end_date: date,
        tickers: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Compute features for a date range.

        Args:
            prices: Price data DataFrame
            start_date: Start date
            end_date: End date
            tickers: Optional list of tickers

        Returns:
            DataFrame with features for all dates
        """
        # Get unique dates
        all_dates = pd.to_datetime(prices["date"]).dt.date.unique()
        dates = sorted([d for d in all_dates if start_date <= d <= end_date])

        all_features = []

        for as_of_date in dates:
            features = self.compute_features(prices, as_of_date, tickers)
            if not features.empty:
                all_features.append(features)

        if not all_features:
            return pd.DataFrame()

        return pd.concat(all_features, ignore_index=True)

    def compute_cross_sectional_features(
        self,
        features: pd.DataFrame,
        as_of_date: date,
    ) -> pd.DataFrame:
        """Compute cross-sectional (rank) features.

        Args:
            features: Individual ticker features
            as_of_date: As-of date

        Returns:
            DataFrame with added rank features
        """
        date_features = features[features["date"] == as_of_date].copy()

        if date_features.empty:
            return features

        # Rank-transform numeric features
        numeric_cols = [c for c in date_features.columns
                       if c.startswith("inst_") and date_features[c].dtype in ["float64", "float32"]]

        for col in numeric_cols:
            rank_col = f"{col}_rank"
            date_features[rank_col] = date_features[col].rank(pct=True)

        return date_features

    @staticmethod
    def get_feature_names() -> List[str]:
        """Get list of feature names."""
        return list(InstrumentFeatures.FEATURE_SPECS.keys())

    @staticmethod
    def get_feature_info() -> Dict[str, Dict]:
        """Get feature specifications."""
        return InstrumentFeatures.FEATURE_SPECS.copy()
