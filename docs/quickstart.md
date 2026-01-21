# Quickstart Guide

This guide will help you get started with Portfolio Predict in a few minutes.

## Installation

### From Source

```bash
# Clone the repository
git clone https://github.com/yourorg/portfolio-predict.git
cd portfolio-predict

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e .
```

### Dependencies

Portfolio Predict requires Python 3.10+ and the following key dependencies:

- **Data Processing**: pandas, numpy, pyarrow
- **Storage**: duckdb
- **ML/Statistics**: scikit-learn, scipy
- **Optimization**: cvxpy
- **Market Data**: yfinance, httpx
- **NLP**: sentence-transformers
- **Visualization**: plotly
- **CLI**: click, rich

## Your First Project

### 1. Initialize a Project

Create a new portfolio optimization project:

```bash
pp init my-portfolio --tickers "SPY,QQQ,TLT,GLD,VNQ"
cd my-portfolio
```

This creates:
```
my-portfolio/
├── portfolio.yaml      # Configuration file
├── data/               # Data storage
│   └── portfolio.duckdb
├── runs/               # Run artifacts
├── models/             # Trained models
└── reports/            # Generated reports
```

### 2. Ingest Market Data

Fetch historical price data:

```bash
# Fetch last 2 years of data
pp ingest --start-date 2022-01-01

# Or fetch specific date range
pp ingest --start-date 2022-01-01 --end-date 2024-01-01

# Include Polymarket data
pp ingest --source all
```

### 3. Build Features

Compute features for model training:

```bash
pp features
```

This computes:
- Instrument features (momentum, volatility, RSI, drawdown)
- Polymarket features (if configured)
- Target variable (forward returns)

### 4. Train the Model

Run walk-forward training:

```bash
pp train

# Or specify model type
pp train --model ridge
pp train --model elastic_net
```

### 5. Generate Forecasts

Produce return forecasts and covariance estimates:

```bash
pp forecast
```

### 6. Optimize Portfolio

Compute optimal portfolio weights:

```bash
pp optimize

# View current weights
pp weights
```

### 7. Generate Report

Create a performance report:

```bash
# HTML report
pp report --format html

# Markdown report
pp report --format markdown
```

## Configuration

Edit `portfolio.yaml` to customize your setup:

```yaml
universe:
  tickers: [SPY, QQQ, IWM, TLT, GLD]
  sectors:
    equity: [SPY, QQQ, IWM]
    bonds: [TLT]
    alternatives: [GLD]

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
```

See `configs/sample.yaml` for a complete example.

## Common Commands

```bash
# Check project status
pp status

# View current portfolio weights
pp weights

# Full pipeline (ingest → features → train → forecast → optimize)
pp run

# Dry run (show what would happen)
pp optimize --dry-run
```

## Getting Help

```bash
# List all commands
pp --help

# Help for specific command
pp train --help
```

## Next Steps

- Read the [Architecture Guide](architecture.md) to understand the system design
- Learn how to [Add Custom Providers](adding_providers.md)
- Understand [Reproducibility](reproducibility.md) features

## Troubleshooting

### Missing Data

If `pp ingest` fails:
1. Check your internet connection
2. Verify ticker symbols are valid
3. Try a smaller date range

### Optimization Fails

If `pp optimize` fails:
1. Ensure you have enough training data (at least 252 days)
2. Check that feature computation completed
3. Review constraint settings (may be infeasible)

### Slow Performance

For large universes:
1. Consider reducing the number of tickers
2. Use a shorter lookback period
3. Simplify the model (ridge instead of elastic_net)
