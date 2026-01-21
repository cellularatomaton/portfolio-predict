"""
Init command implementation for Portfolio Predict CLI.

Creates project structure, default configuration, and initializes DuckDB schema.
"""

from pathlib import Path
from typing import Optional

import yaml
from rich.console import Console

from engine.config.defaults import estimate_defaults
from engine.storage.duckdb_store import DuckDBStore

console = Console()


def run_init(ctx, project_name: Optional[str], tickers: str, template: str):
    """Initialize a new portfolio project."""
    from engine.cli.main import Context

    if ctx.dry_run:
        console.print("[yellow]Dry run mode - no files will be created[/yellow]")

    # Determine project directory
    if project_name:
        project_dir = Path.cwd() / project_name
    else:
        project_dir = Path.cwd()

    console.print(f"Initializing project in: [cyan]{project_dir}[/cyan]")

    # Parse tickers
    ticker_list = [t.strip().upper() for t in tickers.split(",")]
    console.print(f"Universe: [green]{', '.join(ticker_list)}[/green]")

    if ctx.dry_run:
        console.print("\n[yellow]Would create:[/yellow]")
        console.print(f"  - {project_dir}/portfolio.yaml")
        console.print(f"  - {project_dir}/data/portfolio.duckdb")
        console.print(f"  - {project_dir}/runs/")
        console.print(f"  - {project_dir}/models/")
        console.print(f"  - {project_dir}/reports/")
        return

    # Create directory structure
    directories = [
        project_dir,
        project_dir / "data",
        project_dir / "runs",
        project_dir / "models",
        project_dir / "reports",
        project_dir / "configs",
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        if ctx.verbose:
            console.print(f"Created: {directory}")

    # Generate configuration
    config = estimate_defaults(ticker_list)

    # Apply template modifications
    if template == "minimal":
        config_dict = _minimal_config(ticker_list)
    elif template == "advanced":
        config_dict = _advanced_config(ticker_list)
    else:
        config_dict = _default_config(ticker_list)

    # Write configuration
    config_path = project_dir / "portfolio.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)

    console.print(f"Created configuration: [green]{config_path}[/green]")

    # Initialize DuckDB
    db_path = project_dir / "data" / "portfolio.duckdb"
    store = DuckDBStore(db_path)
    store.initialize()

    console.print(f"Initialized database: [green]{db_path}[/green]")

    # Create .pp marker file
    marker_path = project_dir / ".pp"
    marker_path.touch()

    # Summary
    console.print("\n[bold green]Project initialized successfully![/bold green]")
    console.print("\nNext steps:")
    console.print("  1. Review and edit [cyan]portfolio.yaml[/cyan]")
    console.print("  2. Run [cyan]pp ingest[/cyan] to fetch data")
    console.print("  3. Run [cyan]pp features[/cyan] to compute features")
    console.print("  4. Run [cyan]pp train[/cyan] to train model")
    console.print("  5. Run [cyan]pp optimize[/cyan] to generate weights")


def _default_config(tickers: list) -> dict:
    """Generate default configuration."""
    return {
        "universe": {
            "tickers": tickers,
            "sectors": _auto_sector_assignment(tickers),
            "benchmark": "SPY" if "SPY" in tickers else tickers[0],
        },
        "polymarket": {
            "market_ids": [],
            "auto_mapping": {
                "enabled": True,
                "min_confidence": 0.7,
            },
            "min_volume": 10000,
        },
        "rebalancing": {
            "cadence": "weekly",
            "day_of_week": 4,
        },
        "model": {
            "type": "ridge",
            "horizon": 60,
            "min_train_days": 252,
        },
        "optimizer": {
            "type": "mean_variance",
            "risk_aversion": 2.5,
            "transaction_cost": 0.001,
            "constraints": {
                "max_weight": 0.20,
                "long_only": True,
            },
        },
        "providers": {
            "price_provider": "yfinance",
            "price_fallback": "stooq",
        },
        "storage": {
            "data_dir": "data",
            "db_name": "portfolio.duckdb",
            "runs_dir": "runs",
            "models_dir": "models",
        },
    }


def _minimal_config(tickers: list) -> dict:
    """Generate minimal configuration."""
    return {
        "universe": {
            "tickers": tickers,
        },
        "rebalancing": {
            "cadence": "weekly",
        },
        "model": {
            "type": "ridge",
        },
        "optimizer": {
            "type": "mean_variance",
            "constraints": {
                "max_weight": 0.25,
            },
        },
    }


def _advanced_config(tickers: list) -> dict:
    """Generate advanced configuration with all options."""
    base = _default_config(tickers)

    # Add advanced options
    base["model"]["cv_folds"] = 5
    base["model"]["alpha_grid_size"] = 50

    base["optimizer"]["risk_model"] = "ledoit_wolf"
    base["optimizer"]["risk_lookback"] = 252
    base["optimizer"]["auto_calibrate"] = True
    base["optimizer"]["constraints"]["sector_caps"] = {}

    base["polymarket"]["categories"] = ["economics", "finance", "politics"]

    return base


def _auto_sector_assignment(tickers: list) -> dict:
    """Auto-assign tickers to sectors based on common patterns."""
    sector_patterns = {
        "equity_us": ["SPY", "IVV", "VOO", "VTI", "QQQ", "DIA", "IWM", "IJR", "VB"],
        "equity_intl": ["EFA", "VEA", "IEFA", "VWO", "IEMG", "EEM"],
        "fixed_income": ["TLT", "IEF", "SHY", "AGG", "BND", "LQD", "HYG", "TIP"],
        "alternatives": ["GLD", "IAU", "SLV", "USO", "DBC", "VNQ", "IYR"],
        "sector_energy": ["XLE", "VDE", "OIH"],
        "sector_financials": ["XLF", "VFH", "KRE"],
        "sector_technology": ["XLK", "VGT", "SMH"],
        "sector_healthcare": ["XLV", "VHT", "IBB"],
    }

    sectors = {}
    assigned = set()

    for sector, patterns in sector_patterns.items():
        matches = [t for t in tickers if t in patterns]
        if matches:
            sectors[sector] = matches
            assigned.update(matches)

    # Add unassigned to "other"
    unassigned = [t for t in tickers if t not in assigned]
    if unassigned:
        sectors["other"] = unassigned

    return sectors
