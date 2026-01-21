"""
Polymarket feature extraction for Portfolio Predict.

Computes features from Polymarket prediction market data including
price levels, deltas, slopes, volatility, and quality metrics.
"""

from datetime import date, timedelta
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats


class PolymarketFeatures:
    """Feature extraction from Polymarket data."""

    # Feature definitions with windows
    FEATURE_SPECS = {
        "pm_level": {"window": 0, "description": "Current YES probability"},
        "pm_delta_weekly": {"window": 5, "description": "5-day change in probability"},
        "pm_delta_monthly": {"window": 21, "description": "21-day change in probability"},
        "pm_slope": {"window": 40, "description": "40-day linear regression slope"},
        "pm_volatility": {"window": 20, "description": "20-day volatility of price changes"},
        "pm_time_to_resolution": {"window": 0, "description": "Days until market resolution"},
        "pm_quality_weight": {"window": 0, "description": "Quality score based on volume"},
        "pm_momentum": {"window": 10, "description": "10-day momentum indicator"},
        "pm_mean_reversion": {"window": 20, "description": "Deviation from 20-day mean"},
    }

    def __init__(
        self,
        lag_days: int = 1,
    ):
        """Initialize Polymarket features.

        Args:
            lag_days: Days to lag data for leakage prevention
        """
        self.lag_days = lag_days

    def compute_features(
        self,
        prices: pd.DataFrame,
        market_metadata: Dict[str, Dict],
        as_of_date: date,
        market_id: Optional[str] = None,
    ) -> pd.DataFrame:
        """Compute all Polymarket features.

        Args:
            prices: DataFrame with columns [market_id, timestamp, price, volume]
            market_metadata: Dictionary of market metadata by market_id
            as_of_date: As-of date for computation
            market_id: Optional specific market ID

        Returns:
            DataFrame with computed features
        """
        # Apply lag
        cutoff = as_of_date - timedelta(days=self.lag_days)

        # Filter data
        prices = prices.copy()
        prices["date"] = pd.to_datetime(prices["timestamp"]).dt.date
        filtered = prices[prices["date"] <= cutoff]

        if filtered.empty:
            return pd.DataFrame()

        # Get market IDs to process
        if market_id:
            market_ids = [market_id]
        else:
            market_ids = filtered["market_id"].unique().tolist()

        records = []

        for mid in market_ids:
            market_data = filtered[filtered["market_id"] == mid].sort_values("date")

            if market_data.empty:
                continue

            # Get daily prices (last price per day)
            daily = market_data.groupby("date").agg(
                {"price": "last", "volume": "sum"}
            ).reset_index()
            daily = daily.sort_values("date")

            # Get metadata
            metadata = market_metadata.get(mid, {})

            # Compute each feature
            features = self._compute_market_features(daily, metadata, as_of_date)
            features["market_id"] = mid
            features["date"] = as_of_date

            records.append(features)

        if not records:
            return pd.DataFrame()

        return pd.DataFrame(records)

    def _compute_market_features(
        self,
        daily: pd.DataFrame,
        metadata: Dict,
        as_of_date: date,
    ) -> Dict[str, float]:
        """Compute features for a single market.

        Args:
            daily: Daily price data for the market
            metadata: Market metadata
            as_of_date: As-of date

        Returns:
            Dictionary of feature values
        """
        features = {}

        # Price series
        prices = daily["price"].values
        volumes = daily["volume"].values
        n = len(prices)

        # pm_level: Current probability
        features["pm_level"] = prices[-1] if n > 0 else np.nan

        # pm_delta_weekly: 5-day change
        if n >= 5:
            features["pm_delta_weekly"] = prices[-1] - prices[-5]
        else:
            features["pm_delta_weekly"] = np.nan

        # pm_delta_monthly: 21-day change
        if n >= 21:
            features["pm_delta_monthly"] = prices[-1] - prices[-21]
        else:
            features["pm_delta_monthly"] = np.nan

        # pm_slope: 40-day linear regression slope
        if n >= 40:
            x = np.arange(40)
            y = prices[-40:]
            slope, _, _, _, _ = stats.linregress(x, y)
            features["pm_slope"] = slope
        elif n >= 10:
            x = np.arange(n)
            slope, _, _, _, _ = stats.linregress(x, prices)
            features["pm_slope"] = slope
        else:
            features["pm_slope"] = np.nan

        # pm_volatility: 20-day volatility of changes
        if n >= 20:
            changes = np.diff(prices[-20:])
            features["pm_volatility"] = np.std(changes)
        elif n >= 5:
            changes = np.diff(prices)
            features["pm_volatility"] = np.std(changes)
        else:
            features["pm_volatility"] = np.nan

        # pm_time_to_resolution: Days until resolution
        resolution_date = metadata.get("resolution_date")
        if resolution_date:
            if isinstance(resolution_date, str):
                resolution_date = date.fromisoformat(resolution_date)
            days_to_res = (resolution_date - as_of_date).days
            features["pm_time_to_resolution"] = max(0, days_to_res)
        else:
            features["pm_time_to_resolution"] = np.nan

        # pm_quality_weight: Log volume based quality score
        total_volume = metadata.get("total_volume", 0) or volumes.sum()
        features["pm_quality_weight"] = np.log1p(total_volume) / 10

        # pm_momentum: 10-day momentum (price change rate)
        if n >= 10:
            features["pm_momentum"] = (prices[-1] - prices[-10]) / 10
        else:
            features["pm_momentum"] = np.nan

        # pm_mean_reversion: Deviation from 20-day mean
        if n >= 20:
            mean_20 = np.mean(prices[-20:])
            std_20 = np.std(prices[-20:])
            if std_20 > 0:
                features["pm_mean_reversion"] = (prices[-1] - mean_20) / std_20
            else:
                features["pm_mean_reversion"] = 0
        else:
            features["pm_mean_reversion"] = np.nan

        return features

    def compute_aggregate_features(
        self,
        market_features: pd.DataFrame,
        sector_mapping: Dict[str, List[str]],
        as_of_date: date,
    ) -> pd.DataFrame:
        """Compute sector-aggregated Polymarket features.

        Args:
            market_features: Individual market features
            sector_mapping: Mapping from sector to market IDs
            as_of_date: As-of date

        Returns:
            DataFrame with sector-aggregated features
        """
        records = []

        for sector, market_ids in sector_mapping.items():
            sector_markets = market_features[
                market_features["market_id"].isin(market_ids)
            ]

            if sector_markets.empty:
                continue

            # Aggregate with quality weighting
            weights = sector_markets["pm_quality_weight"].values
            weights = weights / weights.sum() if weights.sum() > 0 else np.ones(len(weights)) / len(weights)

            agg_features = {
                "sector": sector,
                "date": as_of_date,
            }

            # Weighted average for numeric features
            numeric_cols = [c for c in sector_markets.columns
                           if c.startswith("pm_") and c != "pm_quality_weight"]

            for col in numeric_cols:
                values = sector_markets[col].values
                valid = ~np.isnan(values)
                if valid.any():
                    agg_features[f"{col}_agg"] = np.average(
                        values[valid], weights=weights[valid]
                    )
                else:
                    agg_features[f"{col}_agg"] = np.nan

            # Also compute dispersion
            for col in ["pm_level", "pm_delta_weekly"]:
                if col in sector_markets.columns:
                    values = sector_markets[col].dropna().values
                    if len(values) > 1:
                        agg_features[f"{col}_dispersion"] = np.std(values)
                    else:
                        agg_features[f"{col}_dispersion"] = 0

            records.append(agg_features)

        return pd.DataFrame(records) if records else pd.DataFrame()

    @staticmethod
    def get_feature_names() -> List[str]:
        """Get list of feature names."""
        return list(PolymarketFeatures.FEATURE_SPECS.keys())

    @staticmethod
    def get_feature_info() -> Dict[str, Dict]:
        """Get feature specifications."""
        return PolymarketFeatures.FEATURE_SPECS.copy()
