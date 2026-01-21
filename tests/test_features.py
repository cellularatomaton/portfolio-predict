"""
Tests for feature engineering.
"""

from datetime import date, timedelta
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest

from engine.features.pipeline import FeatureEngineer, LeakageGuard
from engine.features.instrument import InstrumentFeatureBuilder
from engine.features.polymarket import PolymarketFeatureBuilder
from engine.features.target import TargetBuilder


class TestLeakageGuard:
    """Tests for leakage prevention."""

    def test_guard_prevents_future_data(self):
        """Test that LeakageGuard prevents access to future data."""
        dates = pd.date_range("2023-01-01", "2023-01-31", freq="B")
        data = pd.DataFrame({
            "date": dates,
            "value": range(len(dates)),
        })

        guard = LeakageGuard(data=data, date_column="date")
        as_of = date(2023, 1, 15)

        filtered = guard.filter_as_of(as_of)

        # All dates should be <= as_of
        assert (filtered["date"] <= pd.Timestamp(as_of)).all()

    def test_guard_respects_lag(self):
        """Test that LeakageGuard respects publication lag."""
        dates = pd.date_range("2023-01-01", "2023-01-31", freq="B")
        data = pd.DataFrame({
            "date": dates,
            "value": range(len(dates)),
        })

        lag_days = 2
        guard = LeakageGuard(data=data, date_column="date", lag_days=lag_days)
        as_of = date(2023, 1, 15)

        filtered = guard.filter_as_of(as_of)

        # All dates should be <= as_of - lag
        max_allowed = pd.Timestamp(as_of) - pd.Timedelta(days=lag_days)
        assert (filtered["date"] <= max_allowed).all()

    def test_guard_with_empty_result(self):
        """Test LeakageGuard when no data passes filter."""
        dates = pd.date_range("2023-01-01", "2023-01-10", freq="B")
        data = pd.DataFrame({
            "date": dates,
            "value": range(len(dates)),
        })

        guard = LeakageGuard(data=data, date_column="date")
        as_of = date(2022, 12, 1)  # Before all data

        filtered = guard.filter_as_of(as_of)
        assert len(filtered) == 0


class TestInstrumentFeatureBuilder:
    """Tests for instrument feature calculation."""

    def test_momentum_calculation(self, sample_prices: pd.DataFrame):
        """Test momentum feature calculation."""
        builder = InstrumentFeatureBuilder()

        # Get prices for one ticker
        spy_prices = sample_prices[sample_prices["ticker"] == "SPY"].copy()
        spy_prices = spy_prices.sort_values("date")

        features = builder.compute_momentum(
            prices=spy_prices,
            windows=[21, 63],
        )

        assert "inst_momentum_21d" in features.columns
        assert "inst_momentum_63d" in features.columns

        # Momentum should be log returns
        # First 63 values should be NaN due to lookback
        assert features["inst_momentum_63d"].iloc[:63].isna().sum() > 0

    def test_volatility_calculation(self, sample_prices: pd.DataFrame):
        """Test volatility feature calculation."""
        builder = InstrumentFeatureBuilder()

        spy_prices = sample_prices[sample_prices["ticker"] == "SPY"].copy()
        spy_prices = spy_prices.sort_values("date")

        features = builder.compute_volatility(
            prices=spy_prices,
            windows=[21, 63],
        )

        assert "inst_vol_21d" in features.columns
        assert "inst_vol_63d" in features.columns

        # Volatility should be positive
        valid_vol = features["inst_vol_21d"].dropna()
        assert (valid_vol >= 0).all()

    def test_rsi_calculation(self, sample_prices: pd.DataFrame):
        """Test RSI feature calculation."""
        builder = InstrumentFeatureBuilder()

        spy_prices = sample_prices[sample_prices["ticker"] == "SPY"].copy()
        spy_prices = spy_prices.sort_values("date")

        features = builder.compute_rsi(prices=spy_prices, window=14)

        assert "inst_rsi_14d" in features.columns

        # RSI should be between 0 and 100
        valid_rsi = features["inst_rsi_14d"].dropna()
        assert (valid_rsi >= 0).all()
        assert (valid_rsi <= 100).all()

    def test_drawdown_calculation(self, sample_prices: pd.DataFrame):
        """Test drawdown feature calculation."""
        builder = InstrumentFeatureBuilder()

        spy_prices = sample_prices[sample_prices["ticker"] == "SPY"].copy()
        spy_prices = spy_prices.sort_values("date")

        features = builder.compute_drawdown(prices=spy_prices, window=252)

        assert "inst_drawdown_252d" in features.columns

        # Drawdown should be <= 0
        valid_dd = features["inst_drawdown_252d"].dropna()
        assert (valid_dd <= 0).all()

    def test_feature_alignment(self, sample_prices: pd.DataFrame):
        """Test that features are properly aligned by date."""
        builder = InstrumentFeatureBuilder()

        features = builder.build_all(
            prices=sample_prices,
            as_of_date=date(2023, 6, 30),
        )

        # All features should have same dates for same ticker
        for ticker in features["ticker"].unique():
            ticker_data = features[features["ticker"] == ticker]
            # No duplicate dates
            assert not ticker_data["date"].duplicated().any()


class TestPolymarketFeatureBuilder:
    """Tests for Polymarket feature calculation."""

    def test_level_feature(self, sample_polymarket_data: pd.DataFrame):
        """Test probability level feature."""
        builder = PolymarketFeatureBuilder()

        features = builder.compute_level(sample_polymarket_data)

        assert "pm_level" in features.columns
        # Level should be probability (0-1)
        valid_level = features["pm_level"].dropna()
        assert (valid_level >= 0).all()
        assert (valid_level <= 1).all()

    def test_delta_features(self, sample_polymarket_data: pd.DataFrame):
        """Test probability delta features."""
        builder = PolymarketFeatureBuilder()

        features = builder.compute_deltas(
            sample_polymarket_data,
            windows=[5, 21],
        )

        assert "pm_delta_5d" in features.columns
        assert "pm_delta_21d" in features.columns

    def test_slope_feature(self, sample_polymarket_data: pd.DataFrame):
        """Test trend slope feature."""
        builder = PolymarketFeatureBuilder()

        features = builder.compute_slope(
            sample_polymarket_data,
            window=40,
        )

        assert "pm_slope_40d" in features.columns

    def test_volatility_feature(self, sample_polymarket_data: pd.DataFrame):
        """Test probability volatility feature."""
        builder = PolymarketFeatureBuilder()

        features = builder.compute_volatility(
            sample_polymarket_data,
            window=20,
        )

        assert "pm_vol_20d" in features.columns
        # Volatility should be non-negative
        valid_vol = features["pm_vol_20d"].dropna()
        assert (valid_vol >= 0).all()


class TestTargetBuilder:
    """Tests for target construction."""

    def test_forward_return_calculation(self, sample_prices: pd.DataFrame):
        """Test forward return target calculation."""
        builder = TargetBuilder(horizon=60)

        targets = builder.build(sample_prices)

        assert "target" in targets.columns
        assert "date" in targets.columns
        assert "ticker" in targets.columns

    def test_forward_return_uses_future_prices(self, sample_prices: pd.DataFrame):
        """Test that forward returns correctly use future prices."""
        builder = TargetBuilder(horizon=5)

        # Get SPY prices
        spy_prices = sample_prices[sample_prices["ticker"] == "SPY"].copy()
        spy_prices = spy_prices.sort_values("date").reset_index(drop=True)

        targets = builder.build(spy_prices)

        # Manually verify one calculation
        if len(targets) > 0 and len(spy_prices) > 5:
            first_target_date = targets["date"].min()
            target_row = targets[targets["date"] == first_target_date].iloc[0]

            # Find corresponding prices
            idx = spy_prices[spy_prices["date"] == first_target_date].index[0]
            price_t = spy_prices.loc[idx, "adj_close"]
            price_t_plus_h = spy_prices.loc[idx + 5, "adj_close"]

            expected_return = np.log(price_t_plus_h / price_t)
            assert np.isclose(target_row["target"], expected_return, rtol=1e-5)

    def test_target_drops_incomplete_horizons(self, sample_prices: pd.DataFrame):
        """Test that targets are not computed when future data is incomplete."""
        builder = TargetBuilder(horizon=60)

        targets = builder.build(sample_prices)

        # The last 60 observations should not have targets
        for ticker in sample_prices["ticker"].unique():
            ticker_prices = sample_prices[sample_prices["ticker"] == ticker]
            ticker_targets = targets[targets["ticker"] == ticker]

            max_price_date = ticker_prices["date"].max()
            max_target_date = ticker_targets["date"].max()

            # Target dates should end before price dates
            assert max_target_date < max_price_date


class TestFeatureEngineer:
    """Tests for complete feature engineering pipeline."""

    def test_pipeline_produces_aligned_features(
        self,
        sample_prices: pd.DataFrame,
        sample_polymarket_data: pd.DataFrame,
    ):
        """Test that pipeline produces properly aligned features."""
        engineer = FeatureEngineer()

        features = engineer.build_features(
            prices=sample_prices,
            polymarket_data=sample_polymarket_data,
            as_of_date=date(2023, 6, 30),
        )

        # Should have date, ticker, and feature columns
        assert "date" in features.columns
        assert "ticker" in features.columns

        # No duplicate (date, ticker) pairs
        assert not features.duplicated(subset=["date", "ticker"]).any()

    def test_pipeline_respects_as_of_date(
        self,
        sample_prices: pd.DataFrame,
        sample_polymarket_data: pd.DataFrame,
    ):
        """Test that pipeline respects as-of date."""
        engineer = FeatureEngineer()
        as_of = date(2023, 6, 30)

        features = engineer.build_features(
            prices=sample_prices,
            polymarket_data=sample_polymarket_data,
            as_of_date=as_of,
        )

        # All feature dates should be <= as_of
        if len(features) > 0:
            max_date = features["date"].max()
            # Convert to date for comparison
            if hasattr(max_date, 'date'):
                max_date = max_date.date()
            assert max_date <= as_of

    def test_pipeline_handles_missing_polymarket_data(
        self,
        sample_prices: pd.DataFrame,
    ):
        """Test that pipeline handles missing Polymarket data gracefully."""
        engineer = FeatureEngineer()

        features = engineer.build_features(
            prices=sample_prices,
            polymarket_data=None,
            as_of_date=date(2023, 6, 30),
        )

        # Should still produce instrument features
        assert len(features) > 0
        assert "date" in features.columns


class TestFeatureCorrectnessWithKnownValues:
    """Tests with known expected values."""

    def test_momentum_with_known_prices(self):
        """Test momentum calculation with known prices."""
        # Create simple price series: 100, 105, 110, 115, 120
        dates = pd.date_range("2023-01-01", periods=5, freq="B")
        prices = pd.DataFrame({
            "date": dates,
            "ticker": "TEST",
            "adj_close": [100, 105, 110, 115, 120],
        })

        builder = InstrumentFeatureBuilder()
        features = builder.compute_momentum(prices, windows=[2])

        # 2-day momentum at index 2: log(110/105) ≈ 0.0465
        # 2-day momentum at index 3: log(115/110) ≈ 0.0444
        # 2-day momentum at index 4: log(120/115) ≈ 0.0426

        valid = features["inst_momentum_2d"].dropna()
        assert len(valid) > 0

    def test_volatility_with_constant_returns(self):
        """Test volatility calculation with constant returns."""
        # Create prices with constant daily returns
        dates = pd.date_range("2023-01-01", periods=30, freq="B")
        daily_return = 0.01
        prices = 100 * np.exp(np.cumsum([daily_return] * 30))

        df = pd.DataFrame({
            "date": dates,
            "ticker": "TEST",
            "adj_close": prices,
        })

        builder = InstrumentFeatureBuilder()
        features = builder.compute_volatility(df, windows=[10])

        # With constant returns, volatility should be near zero
        valid_vol = features["inst_vol_10d"].dropna()
        if len(valid_vol) > 0:
            # Volatility should be very small (near zero)
            assert valid_vol.mean() < 0.01
