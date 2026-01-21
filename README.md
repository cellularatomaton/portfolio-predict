# Portfolio Predict

A cross-platform, single-machine portfolio optimization system that uses Polymarket-derived signals to construct long-only sector portfolios.

## Features

- **Polymarket Integration**: Leverage prediction market signals for sector allocation
- **Multiple Models**: Ridge, Elastic Net, and Rolling Correlation models with walk-forward validation
- **Portfolio Optimization**: Mean-variance and max-Sharpe optimization with cvxpy
- **Leakage Prevention**: Strict point-in-time feature computation
- **Reproducibility**: Complete run manifests with config hashing and artifact versioning
- **Local Storage**: DuckDB + Parquet for efficient data management
- **CLI-First**: Full-featured command-line interface with Rich formatting

## Installation

### Requirements

- Python 3.10+
- pip or uv package manager

### From Source

```bash
# Clone the repository
git clone https://github.com/yourorg/portfolio-predict.git
cd portfolio-predict

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install in development mode
pip install -e .
```

## Quick Start

### 1. Initialize a Project

```bash
pp init my-portfolio --tickers "SPY,QQQ,TLT,GLD,VNQ"
cd my-portfolio
```

### 2. Ingest Data

```bash
pp ingest --start-date 2022-01-01
```

### 3. Build Features

```bash
pp features
```

### 4. Train Model

```bash
pp train --model ridge
```

### 5. Generate Forecasts

```bash
pp forecast
```

### 6. Optimize Portfolio

```bash
pp optimize
pp weights  # View results
```

### 7. Generate Report

```bash
pp report --format html
```

## Configuration

Create a `portfolio.yaml` file to configure your strategy:

```yaml
universe:
  tickers: [SPY, QQQ, IWM, TLT, GLD]
  sectors:
    equity: [SPY, QQQ, IWM]
    bonds: [TLT]
    alternatives: [GLD]

polymarket:
  auto_mapping:
    enabled: true
    min_confidence: 0.7

rebalancing:
  cadence: weekly

model:
  type: ridge
  horizon: 60

optimizer:
  type: mean_variance
  risk_aversion: 2.5
  constraints:
    max_weight: 0.25
    long_only: true
    sector_caps:
      equity: 0.60
```

See [`configs/sample.yaml`](configs/sample.yaml) for a complete example.

## CLI Commands

| Command | Description |
|---------|-------------|
| `pp init` | Initialize a new project |
| `pp ingest` | Fetch price and Polymarket data |
| `pp features` | Compute features and targets |
| `pp train` | Train model with walk-forward CV |
| `pp forecast` | Generate return forecasts |
| `pp optimize` | Compute optimal weights |
| `pp weights` | Display current portfolio weights |
| `pp report` | Generate HTML/Markdown report |
| `pp status` | Show project status and run history |

Run `pp --help` or `pp <command> --help` for detailed usage.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                         CLI Layer                            │
└─────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
┌───────────────┐   ┌─────────────────┐   ┌─────────────────┐
│   Providers   │──▶│    Features     │──▶│     Models      │
│ (YFinance,    │   │ (Instrument,    │   │ (Ridge, EN,     │
│  Polymarket)  │   │  Polymarket)    │   │  RollingCorr)   │
└───────────────┘   └─────────────────┘   └─────────────────┘
        │                                          │
        ▼                                          ▼
┌───────────────┐                       ┌─────────────────┐
│    Storage    │◀──────────────────────│    Optimizer    │
│ (DuckDB,      │                       │ (MeanVariance,  │
│  Parquet)     │                       │  MaxSharpe)     │
└───────────────┘                       └─────────────────┘
```

### Key Components

- **Config**: Pydantic-based schema validation with environment variable support
- **Storage**: DuckDB for relational queries, Parquet for time-series
- **Providers**: Pluggable data sources (YFinance, Stooq, Polymarket)
- **Features**: Leakage-guarded feature engineering pipeline
- **Models**: Scikit-learn based models with artifact serialization
- **Optimizer**: cvxpy-based convex optimization with constraint handling
- **Mapping**: NLP-based Polymarket-to-sector mapping using sentence transformers

## Project Structure

```
portfolio-predict/
├── engine/
│   ├── config/         # Configuration schema and loading
│   ├── storage/        # DuckDB and Parquet storage
│   ├── providers/      # Data providers (price, Polymarket)
│   ├── features/       # Feature engineering pipeline
│   ├── models/         # Prediction models
│   ├── backtest/       # Walk-forward backtesting
│   ├── optimizer/      # Portfolio optimization
│   ├── mapping/        # NLP market-to-sector mapping
│   ├── reporting/      # Report generation
│   └── cli/            # Command-line interface
├── tests/              # Test suite
├── configs/            # Sample configurations
└── docs/               # Documentation
```

## Documentation

- [Quickstart Guide](docs/quickstart.md) - Get up and running
- [Architecture](docs/architecture.md) - System design overview
- [Adding Providers](docs/adding_providers.md) - Extend with custom data sources
- [Reproducibility](docs/reproducibility.md) - Run manifests and auditing

## Development

### Running Tests

```bash
pytest tests/
```

### Code Quality

```bash
# Linting
ruff check .

# Type checking
mypy engine/
```

## Constraints and Limitations

- **Long-only**: No short positions supported
- **Single machine**: Not designed for distributed computing
- **Daily rebalancing minimum**: Intraday trading not supported
- **US markets focus**: Primary support for US equities and ETFs

## License

MIT License - see [LICENSE](LICENSE) for details.

## Acknowledgments

- [cvxpy](https://www.cvxpy.org/) for convex optimization
- [yfinance](https://github.com/ranaroussi/yfinance) for market data
- [Polymarket](https://polymarket.com/) for prediction market data
- [sentence-transformers](https://www.sbert.net/) for NLP embeddings
