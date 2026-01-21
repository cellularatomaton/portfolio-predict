# Architecture Guide

This document describes the architecture and design decisions behind Portfolio Predict.

## System Overview

Portfolio Predict is a modular, single-machine portfolio optimization system designed for:

- **Transparency**: Every decision is logged and reproducible
- **Extensibility**: Easy to add new data sources, models, and optimizers
- **Simplicity**: No external dependencies beyond Python and local storage

```
┌─────────────────────────────────────────────────────────────────┐
│                           CLI Layer                              │
│  (init, ingest, features, train, forecast, optimize, report)    │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                        Config Layer                              │
│              (Pydantic schemas, YAML loading)                    │
└─────────────────────────────────────────────────────────────────┘
                                │
        ┌───────────────────────┼───────────────────────┐
        ▼                       ▼                       ▼
┌───────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   Providers   │     │    Features     │     │     Models      │
│ (Price, PM,   │────▶│ (Pipeline,      │────▶│ (Ridge, EN,     │
│  Enrichment)  │     │  Instrument,    │     │  RollingCorr)   │
└───────────────┘     │  Polymarket)    │     └─────────────────┘
        │             └─────────────────┘              │
        │                                              │
        ▼                                              ▼
┌───────────────┐                           ┌─────────────────┐
│    Storage    │                           │    Optimizer    │
│ (DuckDB,      │◀──────────────────────────│ (MV, MaxSharpe, │
│  Parquet)     │                           │  Constraints)   │
└───────────────┘                           └─────────────────┘
        │                                              │
        ▼                                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                       Reporting Layer                            │
│              (Generator, Plots, Templates)                       │
└─────────────────────────────────────────────────────────────────┘
```

## Core Components

### 1. Configuration (`engine/config/`)

The configuration system uses Pydantic for validation and supports:

- **Schema Validation**: Type-safe configuration with clear error messages
- **Environment Variables**: API keys via `${ENV_VAR}` syntax
- **Auto-Estimation**: Smart defaults based on universe characteristics

```python
from engine.config import Config, load_config

config = load_config("portfolio.yaml")
print(config.optimizer.risk_aversion)  # 2.5
```

Key files:
- `schema.py`: Pydantic models for all configuration sections
- `loader.py`: YAML loading with environment variable interpolation
- `defaults.py`: Auto-estimation logic for sensible defaults

### 2. Storage (`engine/storage/`)

Dual storage strategy optimized for different access patterns:

**DuckDB**: Relational queries, aggregations, joins
- Tables: prices, polymarket_prices, features, forecasts, weights
- Schema-enforced with upsert support
- Efficient for analytical queries

**Parquet**: Time-series storage, large scans
- Partitioned by source/ticker/year
- Columnar format for fast reads
- Ideal for feature computation

**Run Manifest**: Reproducibility tracking
- Captures environment, config hash, timing
- Stored as YAML in `/runs/{run_id}/`

```python
from engine.storage import DuckDBStore, ParquetStore

with DuckDBStore("data/portfolio.duckdb") as db:
    prices = db.query_prices(["SPY"], start_date, end_date)
```

### 3. Providers (`engine/providers/`)

Abstract interfaces for data sources with fallback support:

```python
class BasePriceProvider(ABC):
    @abstractmethod
    def fetch(self, tickers: List[str], start: date, end: date) -> pd.DataFrame:
        ...

    @abstractmethod
    def supports_ticker(self, ticker: str) -> bool:
        ...
```

Built-in providers:
- **YFinancePriceProvider**: Primary, no API key required
- **StooqPriceProvider**: Fallback for yfinance failures
- **PolymarketProvider**: REST API for prediction markets
- **YFinanceEnrichmentProvider**: Sector and fundamental data

### 4. Features (`engine/features/`)

Feature engineering with strict leakage prevention:

```python
class LeakageGuard:
    """Ensures point-in-time feature computation."""

    def filter_as_of(self, as_of_date: date) -> pd.DataFrame:
        """Return only data available as of the given date."""
        max_date = as_of_date - timedelta(days=self.lag_days)
        return self.data[self.data[self.date_column] <= max_date]
```

Feature categories:

| Category | Features | Window |
|----------|----------|--------|
| Instrument | momentum_1m, momentum_3m | 21, 63 days |
| Instrument | vol_21d, vol_regime | 21, 126 days |
| Instrument | rsi_14d, drawdown_252d | 14, 252 days |
| Polymarket | pm_level, pm_delta | current, 5/21 days |
| Polymarket | pm_slope, pm_vol | 40, 20 days |

### 5. Models (`engine/models/`)

Pluggable model system with common interface:

```python
class BaseModel(ABC):
    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray, ...) -> ModelArtifact:
        ...

    @abstractmethod
    def predict(self, X: np.ndarray) -> PredictionResult:
        ...

    @abstractmethod
    def diagnostics(self) -> Dict[str, Any]:
        ...
```

Built-in models:
- **RidgeModel**: L2 regularization with auto-alpha via CV
- **ElasticNetModel**: L1+L2 with 2D grid search
- **RollingCorrelationModel**: EWM correlation baseline

Model artifacts are JSON-serialized with versioning support.

### 6. Backtest (`engine/backtest/`)

Walk-forward backtesting framework:

```
Time ─────────────────────────────────────────────▶

Train Window 1    │ Test 1 │
─────────────────────────────
     Train Window 2         │ Test 2 │
     ───────────────────────────────────
          Train Window 3              │ Test 3 │
          ─────────────────────────────────────────
```

Key parameters:
- `min_train_size`: Minimum training window (default: 252 days)
- `test_size`: Test window size (default: 63 days)
- `step_size`: Steps between folds (default: 63 days)
- `gap`: Days between train and test (default: 1)

### 7. Optimizer (`engine/optimizer/`)

Convex portfolio optimization using cvxpy:

**Mean-Variance**:
```
maximize    w^T μ - λ w^T Σ w - c ||w - w_prev||_1
subject to  1^T w = 1, w >= 0, w <= max_weight, sector caps
```

**Max-Sharpe** (Charnes-Cooper transformation):
```
minimize    y^T Σ y
subject to  (μ - rf)^T y = 1, y >= 0
solution    w* = y* / sum(y*)
```

Risk model options:
- **Ledoit-Wolf**: Shrinkage estimator (default)
- **Sample**: Unbiased sample covariance
- **Exponential**: EWMA covariance

### 8. NLP Mapping (`engine/mapping/`)

Automatic Polymarket → Sector mapping using sentence transformers:

```python
from engine.mapping import NLPMapper

mapper = NLPMapper(model_name="all-MiniLM-L6-v2")
mapping = mapper.map_market_to_sector(
    title="Will the Fed cut rates before July 2025?",
    description="Federal Reserve interest rate decision"
)
# Returns: {"sector": "fixed_income", "confidence": 0.85}
```

Confidence scoring combines:
- Embedding similarity (60%)
- Keyword matching (30%)
- Specificity score (10%)

### 9. Reporting (`engine/reporting/`)

Report generation using Jinja2 templates:

- **HTML**: Interactive Plotly charts, styled tables
- **Markdown**: Plain text for version control

Charts include:
- Cumulative returns (vs benchmark)
- Drawdown over time
- Portfolio weights history
- Sector allocation pie chart
- Risk contribution bar chart

## Data Flow

### Complete Pipeline

```
1. Ingest
   └── YFinance/Stooq → DuckDB.prices
   └── Polymarket API → DuckDB.polymarket_prices

2. Features
   └── prices + polymarket → features (with leakage guard)
   └── prices → targets (forward returns)

3. Train
   └── Walk-forward CV → model artifacts
   └── Metrics → run manifest

4. Forecast
   └── Latest features → expected returns (μ)
   └── Recent returns → covariance (Σ)

5. Optimize
   └── μ, Σ, constraints → optimal weights
   └── weights → DuckDB.weights

6. Report
   └── manifest + weights → HTML/Markdown
```

### Leakage Prevention

All feature computation respects point-in-time semantics:

```python
# Feature at date t uses only data up to t - lag
features_at_t = engineer.build_features(
    prices=prices,
    as_of_date=date(2023, 6, 30),
    lag_days=1  # 1-day publication lag
)
```

Targets use strictly future data:
```python
# Target at date t is the return from t to t+horizon
target_at_t = log(price[t + 60] / price[t])
```

## Extension Points

### Adding a New Data Provider

See [Adding Providers](adding_providers.md) for detailed instructions.

### Adding a New Model

1. Create class inheriting from `BaseModel`
2. Implement `fit()`, `predict()`, `diagnostics()`
3. Register in `ModelRegistry`

### Adding a New Optimizer

1. Create class inheriting from `BaseOptimizer`
2. Implement `optimize()` with constraint handling
3. Register in optimizer factory

## Performance Considerations

### Memory Management

- Use DuckDB for large analytical queries
- Stream Parquet files for feature computation
- Lazy loading for sentence transformers

### Computation

- Vectorized numpy operations throughout
- cvxpy compilation cached across calls
- Parallel feature computation where possible

### Storage

- DuckDB: ~10x compression vs CSV
- Parquet: Columnar, efficient for time-series
- JSON artifacts: Human-readable, version control friendly
