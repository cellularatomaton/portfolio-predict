"""
Tests for configuration schema and loader.
"""

from datetime import date
from pathlib import Path
from typing import Dict

import pytest
import yaml

from engine.config.schema import (
    Config,
    UniverseConfig,
    PolymarketConfig,
    RebalancingConfig,
    ModelConfig,
    OptimizerConfig,
    ConstraintsConfig,
    ProvidersConfig,
    StorageConfig,
    RebalanceCadence,
    OptimizationStyle,
    RiskModelType,
    ModelType,
)
from engine.config.loader import ConfigLoader
from engine.config.defaults import ConfigDefaults


class TestUniverseConfig:
    """Tests for UniverseConfig schema."""

    def test_valid_universe(self):
        """Test valid universe configuration."""
        config = UniverseConfig(
            tickers=["SPY", "QQQ", "TLT"],
            sectors={"equity": ["SPY", "QQQ"], "bonds": ["TLT"]},
        )
        assert config.tickers == ["SPY", "QQQ", "TLT"]
        assert len(config.sectors) == 2

    def test_empty_tickers_raises(self):
        """Test that empty tickers list raises validation error."""
        with pytest.raises(ValueError):
            UniverseConfig(tickers=[], sectors={})

    def test_sector_ticker_validation(self):
        """Test that sector tickers must be in universe."""
        with pytest.raises(ValueError):
            UniverseConfig(
                tickers=["SPY", "QQQ"],
                sectors={"equity": ["SPY", "INVALID"]},
            )


class TestRebalancingConfig:
    """Tests for RebalancingConfig schema."""

    def test_valid_weekly(self):
        """Test valid weekly rebalancing."""
        config = RebalancingConfig(cadence=RebalanceCadence.WEEKLY, day_of_week=4)
        assert config.cadence == RebalanceCadence.WEEKLY
        assert config.day_of_week == 4

    def test_valid_monthly(self):
        """Test valid monthly rebalancing."""
        config = RebalancingConfig(cadence=RebalanceCadence.MONTHLY, day_of_month=15)
        assert config.cadence == RebalanceCadence.MONTHLY
        assert config.day_of_month == 15

    def test_default_values(self):
        """Test default values are applied."""
        config = RebalancingConfig()
        assert config.cadence == RebalanceCadence.WEEKLY
        assert config.day_of_week == 4  # Friday


class TestModelConfig:
    """Tests for ModelConfig schema."""

    def test_valid_ridge(self):
        """Test valid ridge model config."""
        config = ModelConfig(type=ModelType.RIDGE, horizon=60, min_train_days=252)
        assert config.type == ModelType.RIDGE
        assert config.horizon == 60

    def test_valid_elastic_net(self):
        """Test valid elastic net model config."""
        config = ModelConfig(
            type=ModelType.ELASTIC_NET,
            horizon=60,
            l1_ratios=[0.1, 0.5, 0.9],
        )
        assert config.type == ModelType.ELASTIC_NET

    def test_horizon_must_be_positive(self):
        """Test horizon validation."""
        with pytest.raises(ValueError):
            ModelConfig(type=ModelType.RIDGE, horizon=0)


class TestOptimizerConfig:
    """Tests for OptimizerConfig schema."""

    def test_valid_mean_variance(self):
        """Test valid mean-variance optimizer config."""
        config = OptimizerConfig(
            type=OptimizationStyle.MEAN_VARIANCE,
            risk_aversion=2.5,
            constraints=ConstraintsConfig(max_weight=0.2, long_only=True),
        )
        assert config.type == OptimizationStyle.MEAN_VARIANCE
        assert config.risk_aversion == 2.5

    def test_valid_max_sharpe(self):
        """Test valid max-sharpe optimizer config."""
        config = OptimizerConfig(
            type=OptimizationStyle.MAX_SHARPE,
            risk_free_rate=0.05,
        )
        assert config.type == OptimizationStyle.MAX_SHARPE

    def test_risk_aversion_must_be_positive(self):
        """Test risk aversion validation."""
        with pytest.raises(ValueError):
            OptimizerConfig(
                type=OptimizationStyle.MEAN_VARIANCE,
                risk_aversion=-1.0,
            )


class TestConstraintsConfig:
    """Tests for ConstraintsConfig schema."""

    def test_valid_constraints(self):
        """Test valid constraints."""
        config = ConstraintsConfig(
            max_weight=0.25,
            min_weight=0.0,
            long_only=True,
            sector_caps={"equity": 0.6},
        )
        assert config.max_weight == 0.25
        assert config.long_only is True

    def test_max_weight_range(self):
        """Test max_weight must be in (0, 1]."""
        with pytest.raises(ValueError):
            ConstraintsConfig(max_weight=1.5)

    def test_min_weight_range(self):
        """Test min_weight must be in [0, 1)."""
        with pytest.raises(ValueError):
            ConstraintsConfig(min_weight=-0.1)


class TestFullConfig:
    """Tests for full Config schema."""

    def test_valid_full_config(self, sample_config_dict: Dict):
        """Test valid full configuration."""
        config = Config(**sample_config_dict)
        assert config.universe.tickers == ["SPY", "QQQ", "IWM", "TLT", "GLD"]
        assert config.model.type == ModelType.RIDGE
        assert config.optimizer.risk_aversion == 2.5

    def test_config_to_dict(self, sample_config_dict: Dict):
        """Test config serialization to dict."""
        config = Config(**sample_config_dict)
        result = config.model_dump()
        assert "universe" in result
        assert "model" in result
        assert "optimizer" in result


class TestConfigLoader:
    """Tests for ConfigLoader."""

    def test_load_yaml(self, temp_project: Path):
        """Test loading config from YAML file."""
        loader = ConfigLoader()
        config = loader.load(temp_project / "portfolio.yaml")
        assert config is not None
        assert len(config.universe.tickers) == 5

    def test_load_with_env_vars(self, temp_project: Path, monkeypatch):
        """Test environment variable interpolation."""
        monkeypatch.setenv("TEST_API_KEY", "secret123")

        # Create config with env var
        config_content = """
universe:
  tickers: [SPY]
  sectors:
    equity: [SPY]

providers:
  polygon_api_key: ${TEST_API_KEY}
"""
        (temp_project / "test_config.yaml").write_text(config_content)

        loader = ConfigLoader()
        config = loader.load(temp_project / "test_config.yaml")
        assert config.providers.polygon_api_key == "secret123"

    def test_load_nonexistent_raises(self):
        """Test loading non-existent file raises error."""
        loader = ConfigLoader()
        with pytest.raises(FileNotFoundError):
            loader.load(Path("/nonexistent/config.yaml"))

    def test_load_invalid_yaml_raises(self, tmp_path: Path):
        """Test loading invalid YAML raises error."""
        bad_yaml = tmp_path / "bad.yaml"
        bad_yaml.write_text("invalid: yaml: content: [")

        loader = ConfigLoader()
        with pytest.raises(yaml.YAMLError):
            loader.load(bad_yaml)

    def test_config_hash_deterministic(self, temp_project: Path):
        """Test that config hash is deterministic."""
        loader = ConfigLoader()
        config1 = loader.load(temp_project / "portfolio.yaml")
        config2 = loader.load(temp_project / "portfolio.yaml")

        hash1 = loader.compute_hash(config1)
        hash2 = loader.compute_hash(config2)
        assert hash1 == hash2


class TestConfigDefaults:
    """Tests for ConfigDefaults auto-estimation."""

    def test_estimate_risk_aversion(self):
        """Test risk aversion estimation."""
        # Conservative investor
        ra = ConfigDefaults.estimate_risk_aversion(
            target_vol=0.10,
            expected_return=0.08,
        )
        assert ra > 0
        assert ra > 2.0  # Should be relatively conservative

    def test_estimate_max_weight(self):
        """Test max weight estimation based on universe size."""
        # Small universe should allow higher weights
        max_w_small = ConfigDefaults.estimate_max_weight(n_assets=5)
        assert max_w_small >= 0.2

        # Large universe should have lower max weight
        max_w_large = ConfigDefaults.estimate_max_weight(n_assets=50)
        assert max_w_large < max_w_small

    def test_estimate_lookback(self):
        """Test lookback period estimation."""
        lookback = ConfigDefaults.estimate_lookback(horizon=60)
        assert lookback >= 252  # At least 1 year
        assert lookback >= horizon * 4  # At least 4x horizon

    def test_get_default_config(self):
        """Test generating default config for tickers."""
        tickers = ["SPY", "QQQ", "TLT"]
        config = ConfigDefaults.get_default_config(tickers)

        assert config.universe.tickers == tickers
        assert config.model.horizon > 0
        assert config.optimizer.risk_aversion > 0
