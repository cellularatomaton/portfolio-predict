"""
Features command implementation for Portfolio Predict CLI.

Computes feature tables with leakage prevention.
"""

from datetime import date, timedelta
from pathlib import Path
from typing import List, Optional

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from engine.config.loader import load_config
from engine.features.instrument import InstrumentFeatures
from engine.features.polymarket import PolymarketFeatures
from engine.features.target import TargetBuilder
from engine.storage.duckdb_store import DuckDBStore

console = Console()


def run_features(ctx, start_date, end_date, features: List[str]):
    """Build feature tables."""
    # Load configuration
    if ctx.config_path and ctx.config_path.exists():
        config = load_config(ctx.config_path)
    else:
        console.print("[red]No configuration found. Run 'pp init' first.[/red]")
        return

    project_root = ctx.project_root or Path.cwd()

    # Initialize storage
    db_path = project_root / config.storage.data_dir / config.storage.db_name
    store = DuckDBStore(db_path)

    # Get date range from data
    min_date, max_date = store.get_date_range("prices")

    if min_date is None:
        console.print("[red]No price data found. Run 'pp ingest' first.[/red]")
        return

    # Determine computation range
    if start_date:
        start = start_date.date()
    else:
        # Need enough history for features
        start = min_date + timedelta(days=252)

    if end_date:
        end = end_date.date()
    else:
        end = max_date

    console.print(f"Computing features from [cyan]{start}[/cyan] to [cyan]{end}[/cyan]")

    if ctx.dry_run:
        console.print("[yellow]Dry run - no features will be computed[/yellow]")
        return

    # Get price data
    prices = store.get_prices(start_date=min_date, end_date=end)

    if prices.empty:
        console.print("[red]No price data available[/red]")
        return

    tickers = config.universe.tickers

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        # Compute instrument features
        task = progress.add_task("Computing instrument features...", total=None)

        inst_features = InstrumentFeatures(lag_days=1)
        inst_df = inst_features.compute_features_batch(
            prices, start, end, tickers
        )

        progress.update(task, description="Computing Polymarket features...")

        # Compute Polymarket features (if data available)
        pm_df = None
        pm_prices = store.get_polymarket_prices(start_date=min_date, end_date=end)

        if not pm_prices.empty:
            # Get market metadata
            with store.connection() as conn:
                markets_df = conn.execute(
                    "SELECT market_id, title, resolution_date, total_volume FROM polymarket_markets"
                ).fetchdf()

            market_metadata = {}
            for _, row in markets_df.iterrows():
                market_metadata[row["market_id"]] = row.to_dict()

            pm_features = PolymarketFeatures(lag_days=1)
            pm_df = pm_features.compute_features(
                pm_prices, market_metadata, end
            )

        progress.update(task, description="Computing targets...")

        # Compute targets
        target_builder = TargetBuilder(
            horizon_days=config.model.horizon,
            use_log_returns=True,
        )
        targets_df = target_builder.compute_targets(prices, tickers=tickers)

        progress.update(task, description="Storing features...")

        # Convert to long format and store
        feature_records = []

        # Instrument features
        if not inst_df.empty:
            for col in inst_df.columns:
                if col.startswith("inst_"):
                    for _, row in inst_df.iterrows():
                        feature_records.append({
                            "date": row["date"],
                            "ticker": row["ticker"],
                            "feature_name": col,
                            "value": row[col],
                        })

        # Polymarket features (aggregate to ticker level if available)
        # This would require sector mapping - simplified for now

        # Store features
        if feature_records:
            import pandas as pd
            features_long = pd.DataFrame(feature_records)
            rows = store.upsert_features(features_long)
            console.print(f"Stored [green]{rows}[/green] feature records")

        # Store targets separately (they're the forward returns)
        if not targets_df.empty:
            # Store as a feature called "target"
            target_records = []
            for _, row in targets_df.iterrows():
                target_records.append({
                    "date": row["date"],
                    "ticker": row["ticker"],
                    "feature_name": "target",
                    "value": row["target"],
                })

            import pandas as pd
            targets_long = pd.DataFrame(target_records)
            store.upsert_features(targets_long)
            console.print(f"Stored [green]{len(targets_long)}[/green] target records")

    console.print("\n[bold green]Feature computation complete![/bold green]")
