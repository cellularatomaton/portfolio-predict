"""
Pydantic models for configuration validation.

Defines all configuration schemas with validation, defaults,
and cross-field validation rules.
"""

from datetime import date
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class RebalanceCadence(str, Enum):
    """Portfolio rebalancing frequency."""

    DAILY = "daily"
    WEEKLY = "weekly"
    BIWEEKLY = "biweekly"
    MONTHLY = "monthly"
    QUARTERLY = "quarterly"


class OptimizationStyle(str, Enum):
    """Portfolio optimization method."""

    MEAN_VARIANCE = "mean_variance"
    MAX_SHARPE = "max_sharpe"
    MIN_VARIANCE = "min_variance"
    RISK_PARITY = "risk_parity"


class RiskModelType(str, Enum):
    """Covariance estimation method."""

    LEDOIT_WOLF = "ledoit_wolf"
    SAMPLE = "sample"
    EXPONENTIAL = "exponential"
    FACTOR = "factor"


class CorrelationModelType(str, Enum):
    """Correlation model for predictions."""

    ROLLING = "rolling"
    EXPANDING = "expanding"
    EXPONENTIAL = "exponential"


class ModelType(str, Enum):
    """Prediction model type."""

    RIDGE = "ridge"
    ELASTIC_NET = "elastic_net"
    ROLLING_CORR = "rolling_corr"
    ENSEMBLE = "ensemble"


class UniverseConfig(BaseModel):
    """Configuration for investment universe."""

    tickers: List[str] = Field(
        default_factory=list,
        description="List of ticker symbols in the universe",
    )
    sectors: Dict[str, List[str]] = Field(
        default_factory=dict,
        description="Mapping of sector names to constituent tickers",
    )
    benchmark: Optional[str] = Field(
        default="SPY",
        description="Benchmark ticker for performance comparison",
    )

    @field_validator("tickers", mode="before")
    @classmethod
    def parse_tickers(cls, v: Any) -> List[str]:
        """Parse tickers from string or list."""
        if isinstance(v, str):
            return [t.strip().upper() for t in v.split(",")]
        return [t.upper() for t in v]

    @model_validator(mode="after")
    def validate_sectors(self) -> "UniverseConfig":
        """Ensure all sector tickers are in the main ticker list."""
        all_sector_tickers = set()
        for sector_tickers in self.sectors.values():
            all_sector_tickers.update(sector_tickers)

        if self.tickers:
            missing = all_sector_tickers - set(self.tickers)
            if missing:
                raise ValueError(
                    f"Sector tickers not in universe: {missing}"
                )
        return self


class AutoMappingConfig(BaseModel):
    """Configuration for automatic Polymarket-to-sector mapping."""

    enabled: bool = Field(default=True, description="Enable NLP-based auto-mapping")
    min_confidence: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Minimum confidence score for mapping acceptance",
    )
    model_name: str = Field(
        default="all-MiniLM-L6-v2",
        description="Sentence transformer model for embeddings",
    )


class PolymarketConfig(BaseModel):
    """Configuration for Polymarket data source."""

    market_ids: List[str] = Field(
        default_factory=list,
        description="Specific market IDs to track",
    )
    auto_mapping: AutoMappingConfig = Field(
        default_factory=AutoMappingConfig,
        description="Auto-mapping configuration",
    )
    min_volume: float = Field(
        default=10000.0,
        ge=0,
        description="Minimum market volume threshold",
    )
    categories: List[str] = Field(
        default_factory=lambda: ["economics", "finance", "politics"],
        description="Market categories to consider",
    )


class RebalancingConfig(BaseModel):
    """Configuration for portfolio rebalancing."""

    cadence: RebalanceCadence = Field(
        default=RebalanceCadence.WEEKLY,
        description="Rebalancing frequency",
    )
    day_of_week: int = Field(
        default=4,
        ge=0,
        le=6,
        description="Day of week for rebalancing (0=Monday, 4=Friday)",
    )
    skip_holidays: bool = Field(
        default=True,
        description="Skip rebalancing on market holidays",
    )


class ModelConfig(BaseModel):
    """Configuration for prediction model."""

    type: ModelType = Field(
        default=ModelType.RIDGE,
        description="Model type",
    )
    horizon: int = Field(
        default=60,
        ge=1,
        le=252,
        description="Forecast horizon in trading days",
    )
    min_train_days: int = Field(
        default=252,
        ge=63,
        description="Minimum training window in days",
    )
    cv_folds: int = Field(
        default=5,
        ge=2,
        le=10,
        description="Number of cross-validation folds",
    )
    alpha_grid_size: int = Field(
        default=50,
        ge=10,
        le=100,
        description="Size of alpha grid for regularization search",
    )
    l1_ratios: List[float] = Field(
        default_factory=lambda: [0.1, 0.3, 0.5, 0.7, 0.9, 0.95],
        description="L1 ratios for Elastic Net",
    )
    correlation_halflife: int = Field(
        default=20,
        ge=5,
        le=126,
        description="Halflife for rolling correlation in days",
    )


class ConstraintsConfig(BaseModel):
    """Portfolio optimization constraints."""

    fully_invested: bool = Field(
        default=True,
        description="Require weights sum to 1",
    )
    long_only: bool = Field(
        default=True,
        description="No short positions allowed",
    )
    max_weight: float = Field(
        default=0.20,
        gt=0,
        le=1.0,
        description="Maximum weight per asset",
    )
    min_weight: float = Field(
        default=0.0,
        ge=0,
        lt=1.0,
        description="Minimum weight per asset (if held)",
    )
    sector_caps: Dict[str, float] = Field(
        default_factory=dict,
        description="Maximum allocation per sector",
    )
    max_turnover: Optional[float] = Field(
        default=None,
        ge=0,
        le=2.0,
        description="Maximum turnover per rebalance",
    )

    @model_validator(mode="after")
    def validate_weights(self) -> "ConstraintsConfig":
        """Ensure weight constraints are consistent."""
        if self.min_weight >= self.max_weight:
            raise ValueError("min_weight must be less than max_weight")
        return self


class OptimizerConfig(BaseModel):
    """Configuration for portfolio optimizer."""

    type: OptimizationStyle = Field(
        default=OptimizationStyle.MEAN_VARIANCE,
        description="Optimization method",
    )
    risk_aversion: float = Field(
        default=2.5,
        ge=0.1,
        le=100.0,
        description="Risk aversion parameter (lambda)",
    )
    transaction_cost: float = Field(
        default=0.001,
        ge=0,
        le=0.1,
        description="Transaction cost coefficient",
    )
    risk_model: RiskModelType = Field(
        default=RiskModelType.LEDOIT_WOLF,
        description="Covariance estimation method",
    )
    risk_lookback: int = Field(
        default=252,
        ge=63,
        le=756,
        description="Lookback period for risk estimation in days",
    )
    constraints: ConstraintsConfig = Field(
        default_factory=ConstraintsConfig,
        description="Portfolio constraints",
    )
    risk_free_rate: float = Field(
        default=0.05,
        ge=0,
        le=0.2,
        description="Annual risk-free rate for Sharpe calculations",
    )
    auto_calibrate: bool = Field(
        default=False,
        description="Auto-calibrate risk aversion and transaction cost",
    )


class ProvidersConfig(BaseModel):
    """Configuration for data providers."""

    price_provider: str = Field(
        default="yfinance",
        description="Primary price data provider",
    )
    price_fallback: Optional[str] = Field(
        default="stooq",
        description="Fallback price provider",
    )
    enrichment_provider: str = Field(
        default="yfinance",
        description="Provider for sector/fundamental data",
    )
    polymarket_base_url: str = Field(
        default="https://clob.polymarket.com",
        description="Polymarket API base URL",
    )
    cache_ttl_hours: int = Field(
        default=24,
        ge=1,
        le=168,
        description="Cache TTL for API responses in hours",
    )
    request_timeout: int = Field(
        default=30,
        ge=5,
        le=120,
        description="API request timeout in seconds",
    )
    max_retries: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Maximum retry attempts for failed requests",
    )


class StorageConfig(BaseModel):
    """Configuration for data storage."""

    data_dir: str = Field(
        default="data",
        description="Directory for data storage",
    )
    db_name: str = Field(
        default="portfolio.duckdb",
        description="DuckDB database filename",
    )
    runs_dir: str = Field(
        default="runs",
        description="Directory for run manifests",
    )
    models_dir: str = Field(
        default="models",
        description="Directory for model artifacts",
    )


class Config(BaseModel):
    """Root configuration for Portfolio Predict."""

    universe: UniverseConfig = Field(
        default_factory=UniverseConfig,
        description="Investment universe configuration",
    )
    polymarket: PolymarketConfig = Field(
        default_factory=PolymarketConfig,
        description="Polymarket data source configuration",
    )
    rebalancing: RebalancingConfig = Field(
        default_factory=RebalancingConfig,
        description="Rebalancing configuration",
    )
    model: ModelConfig = Field(
        default_factory=ModelConfig,
        description="Prediction model configuration",
    )
    optimizer: OptimizerConfig = Field(
        default_factory=OptimizerConfig,
        description="Portfolio optimizer configuration",
    )
    providers: ProvidersConfig = Field(
        default_factory=ProvidersConfig,
        description="Data providers configuration",
    )
    storage: StorageConfig = Field(
        default_factory=StorageConfig,
        description="Storage configuration",
    )
    start_date: Optional[date] = Field(
        default=None,
        description="Start date for data (auto-estimated if not set)",
    )
    end_date: Optional[date] = Field(
        default=None,
        description="End date for data (defaults to today)",
    )
    seed: Optional[int] = Field(
        default=42,
        description="Random seed for reproducibility",
    )

    @model_validator(mode="after")
    def validate_dates(self) -> "Config":
        """Validate date range if both dates are specified."""
        if self.start_date and self.end_date:
            if self.start_date >= self.end_date:
                raise ValueError("start_date must be before end_date")
        return self
