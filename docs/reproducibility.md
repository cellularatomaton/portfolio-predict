# Reproducibility Guide

Portfolio Predict is designed with reproducibility as a core principle. Every run can be traced, audited, and reproduced.

## Run Manifests

Every execution creates a run manifest that captures the complete state:

```yaml
# runs/20240115_143022_abc123/manifest.yaml
run_id: 20240115_143022_abc123
status: completed
started_at: 2024-01-15T14:30:22.456789
completed_at: 2024-01-15T14:35:47.123456

environment:
  python_version: "3.11.5"
  platform: darwin
  machine: arm64
  portfolio_predict_version: "0.1.0"

config_hash: a1b2c3d4e5f6...

timing:
  ingest: 45.2
  features: 12.3
  train: 120.5
  forecast: 5.1
  optimize: 2.3
  total: 185.4

metrics:
  sharpe_ratio: 1.23
  annualized_return: 0.0842
  annualized_volatility: 0.1256
  max_drawdown: -0.0823
```

### Accessing Run History

```bash
# List recent runs
pp status --history

# View specific run
pp status --run-id 20240115_143022_abc123

# Compare two runs
pp status --compare 20240115_143022_abc123 20240120_091532_def456
```

### Programmatic Access

```python
from engine.storage import ManifestStore

store = ManifestStore("runs")

# Get latest run
latest = store.get_latest()
print(f"Sharpe: {latest.metrics['sharpe_ratio']}")

# List all runs
for manifest in store.list_runs():
    print(f"{manifest.run_id}: {manifest.status}")
```

## Configuration Hashing

Every configuration is hashed to enable exact reproduction:

```python
from engine.config import ConfigLoader

loader = ConfigLoader()
config = loader.load("portfolio.yaml")
config_hash = loader.compute_hash(config)
print(f"Config hash: {config_hash}")
```

The hash is computed from the resolved configuration (after environment variable interpolation and default filling).

### Resolved Config Storage

A resolved copy of the configuration is saved with each run:

```
runs/20240115_143022_abc123/
├── manifest.yaml
├── resolved_config.yaml    # Complete resolved config
└── weights.csv             # Output weights
```

## Data Versioning

### Price Data

Price data is stored with ingestion metadata:

```sql
-- DuckDB schema
CREATE TABLE prices (
    ticker VARCHAR,
    date DATE,
    open DOUBLE,
    high DOUBLE,
    low DOUBLE,
    close DOUBLE,
    adj_close DOUBLE,
    volume BIGINT,
    ingested_at TIMESTAMP,      -- When data was fetched
    source VARCHAR              -- Data provider used
);
```

### Point-in-Time Queries

Query data as it was at a specific point:

```python
from engine.storage import DuckDBStore

with DuckDBStore("data/portfolio.duckdb") as db:
    # Get prices as they were known on 2024-01-15
    prices = db.query_prices_as_of(
        tickers=["SPY", "QQQ"],
        as_of_date=date(2024, 1, 15),
    )
```

## Model Artifacts

### Artifact Structure

Model artifacts capture everything needed for reproduction:

```json
{
  "model_name": "ridge",
  "model_version": "1.0.0",
  "created_at": "2024-01-15T14:32:15.123456",
  "fitted_params": {
    "alpha": 1.234,
    "coef": [0.1, 0.2, -0.05, ...],
    "intercept": 0.001
  },
  "hyperparameters": {
    "alpha_range": [0.0001, 10000],
    "n_alphas": 50
  },
  "feature_names": [
    "inst_momentum_1m",
    "inst_momentum_3m",
    "inst_vol_21d",
    ...
  ],
  "training_metadata": {
    "n_samples": 12500,
    "n_features": 10,
    "train_start": "2022-01-03",
    "train_end": "2023-12-29",
    "cv_scores": [0.012, 0.015, 0.011, 0.014, 0.013]
  }
}
```

### Artifact Versioning

```
models/
├── ridge/
│   ├── v1.0.0_20240115_abc123.json
│   ├── v1.0.0_20240120_def456.json
│   └── latest -> v1.0.0_20240120_def456.json
└── elastic_net/
    └── ...
```

### Loading Previous Models

```python
from engine.models import ArtifactManager

manager = ArtifactManager("models")

# Load latest
model = manager.load_latest("ridge")

# Load specific version
model = manager.load("models/ridge/v1.0.0_20240115_abc123.json")

# Reproduce predictions
predictions = model.predict(features)
```

## Reproducing a Run

### From Manifest

```bash
# Reproduce exact run from manifest
pp reproduce --run-id 20240115_143022_abc123

# This will:
# 1. Load the resolved config from the run
# 2. Use the same random seeds
# 3. Replay all steps
```

### From Config Hash

```bash
# Find run by config hash
pp status --config-hash a1b2c3d4e5f6

# Reproduce with matching config
pp run --config-hash a1b2c3d4e5f6
```

### Manual Reproduction

```python
from engine.storage import ManifestStore
from engine.config import ConfigLoader
from engine.pipeline import Pipeline

# Load manifest
store = ManifestStore("runs")
manifest = store.get("20240115_143022_abc123")

# Load resolved config
loader = ConfigLoader()
config = loader.load(f"runs/{manifest.run_id}/resolved_config.yaml")

# Run pipeline
pipeline = Pipeline(config)
pipeline.run()
```

## Random Seeds

Random operations use deterministic seeds:

```python
import numpy as np
from datetime import date

def get_seed(base_seed: int, date: date) -> int:
    """Generate deterministic seed from base and date."""
    return base_seed + date.toordinal()

# Usage in model training
np.random.seed(get_seed(42, training_date))
```

Configuration:

```yaml
# portfolio.yaml
random_seed: 42  # Base seed for reproducibility
```

## Audit Trail

### Command History

Every command is logged:

```
logs/commands.log
2024-01-15 14:30:22 | pp ingest --start-date 2022-01-01
2024-01-15 14:31:15 | pp features
2024-01-15 14:32:00 | pp train
...
```

### Data Lineage

Track how data flows through the system:

```python
from engine.lineage import LineageTracker

tracker = LineageTracker()

# Record data transformation
tracker.record(
    input_tables=["prices"],
    output_table="features",
    transformation="instrument_features",
    parameters={"lookback": 252},
)

# Query lineage
lineage = tracker.get_lineage("weights")
print(lineage.to_graph())
```

## Comparison Tools

### Config Diff

```bash
# Compare two configs
pp config diff portfolio_v1.yaml portfolio_v2.yaml
```

Output:
```diff
  model:
    type: ridge
-   horizon: 60
+   horizon: 90
  optimizer:
-   risk_aversion: 2.5
+   risk_aversion: 3.0
```

### Results Diff

```bash
# Compare results of two runs
pp compare 20240115_143022_abc123 20240120_091532_def456
```

Output:
```
Metric               Run 1      Run 2      Delta
─────────────────────────────────────────────────
Sharpe Ratio         1.23       1.45       +0.22
Annual Return        8.42%      9.15%      +0.73%
Volatility           12.56%     11.82%     -0.74%
Max Drawdown         -8.23%     -7.15%     +1.08%
```

## Best Practices

### 1. Always Use Config Files

```bash
# Good: Explicit config
pp run --config portfolio.yaml

# Avoid: Inline parameters (harder to reproduce)
pp optimize --risk-aversion 2.5 --max-weight 0.25
```

### 2. Version Control Configs

```bash
git add portfolio.yaml
git commit -m "Update risk aversion to 3.0"
```

### 3. Document Changes

Include change rationale in commit messages:

```
feat: increase risk aversion to 3.0

Market volatility has increased; adjusting risk tolerance
to maintain target volatility of 12%.

Config hash: a1b2c3d4
Previous run: 20240115_143022_abc123
```

### 4. Archive Important Runs

```bash
# Tag important runs for preservation
pp archive --run-id 20240115_143022_abc123 --tag "q1-2024-production"

# List archived runs
pp archive --list
```

### 5. Regular Backups

```bash
# Backup entire project state
pp backup --output portfolio-backup-20240115.tar.gz
```
