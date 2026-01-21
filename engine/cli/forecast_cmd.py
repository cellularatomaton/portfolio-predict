"""
Forecast command implementation for Portfolio Predict CLI.

Generates expected return (mu) and covariance (Sigma) estimates.
"""

from datetime import date
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from engine.config.loader import load_config
from engine.models.artifacts import ArtifactManager
from engine.optimizer.risk_models import get_risk_model
from engine.storage.duckdb_store import DuckDBStore
from engine.storage.manifest import ManifestManager

console = Console()


def run_forecast(ctx, model_version: Optional[str], as_of_date):
    """Generate return forecasts."""
    # Load configuration
    if ctx.config_path and ctx.config_path.exists():
        config = load_config(ctx.config_path)
    else:
        console.print("[red]No configuration found. Run 'pp init' first.[/red]")
        return

    project_root = ctx.project_root or Path.cwd()

    # Determine as-of date
    if as_of_date:
        forecast_date = as_of_date.date()
    else:
        forecast_date = date.today()

    console.print(f"Generating forecasts as of [cyan]{forecast_date}[/cyan]")

    if ctx.dry_run:
        console.print("[yellow]Dry run - no forecasts will be generated[/yellow]")
        return

    # Initialize storage
    db_path = project_root / config.storage.data_dir / config.storage.db_name
    store = DuckDBStore(db_path)

    # Load model
    artifact_manager = ArtifactManager(project_root / config.storage.models_dir)

    try:
        model = artifact_manager.load_model(
            config.model.type.value if hasattr(config.model.type, 'value') else config.model.type,
            version=model_version,
        )
    except FileNotFoundError:
        console.print("[red]No trained model found. Run 'pp train' first.[/red]")
        return

    console.print(f"Using model: [cyan]{model.name}[/cyan] v{model._artifact.model_version}")

    tickers = config.universe.tickers

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Loading features...", total=None)

        # Get latest features
        features_df = store.get_features(
            tickers=tickers,
            end_date=forecast_date,
            as_wide=True,
        )

        if features_df.empty:
            console.print("[red]No features found for forecast date[/red]")
            return

        # Get latest date's features
        latest_date = features_df["date"].max()
        latest_features = features_df[features_df["date"] == latest_date]

        progress.update(task, description="Generating expected returns...")

        # Prepare features
        feature_cols = [c for c in model._feature_names if c in latest_features.columns]

        if not feature_cols:
            console.print("[red]No matching features found[/red]")
            return

        X = latest_features[feature_cols]

        # Generate predictions
        predictions = model.predict(X)

        progress.update(task, description="Estimating covariance...")

        # Get returns for covariance
        prices = store.get_prices(tickers=tickers)

        if prices.empty:
            console.print("[red]No price data for covariance estimation[/red]")
            return

        # Compute returns
        returns_pivot = prices.pivot(index="date", columns="ticker", values="adj_close")
        returns_pivot = returns_pivot.pct_change().dropna()

        # Filter to configured tickers
        returns_pivot = returns_pivot[[t for t in tickers if t in returns_pivot.columns]]

        # Estimate covariance
        risk_model_type = config.optimizer.risk_model.value if hasattr(config.optimizer.risk_model, 'value') else config.optimizer.risk_model
        risk_model = get_risk_model(risk_model_type)
        cov = risk_model.estimate(returns_pivot.tail(config.optimizer.risk_lookback))

        # Annualize
        cov = cov * 252

        progress.update(task, description="Storing forecasts...")

        # Create run manifest
        manifest_manager = ManifestManager(project_root / config.storage.runs_dir)
        manifest = manifest_manager.create(
            name=f"forecast_{forecast_date}",
            description=f"Forecast as of {forecast_date}",
            tags=["forecast"],
        )
        manifest.start()

        # Store forecasts
        forecast_df = pd.DataFrame({
            "date": [forecast_date] * len(tickers),
            "ticker": latest_features["ticker"].values,
            "expected_return": predictions.mu,
            "uncertainty": predictions.uncertainty,
            "model_name": model.name,
        })

        # Handle CI if available
        if predictions.confidence_interval:
            forecast_df["confidence_lower"] = predictions.confidence_interval[0]
            forecast_df["confidence_upper"] = predictions.confidence_interval[1]

        store.upsert_forecasts(forecast_df, manifest.run_id)

        # Store covariance
        store.upsert_covariance(
            cov,
            list(returns_pivot.columns),
            manifest.run_id,
            forecast_date,
        )

        manifest.add_artifact("forecasts", f"run_id:{manifest.run_id}")
        manifest.complete()
        manifest_manager.save(manifest)

    # Display summary
    _display_forecast_summary(forecast_df, tickers)

    console.print(f"\nRun ID: [cyan]{manifest.run_id}[/cyan]")
    console.print("[bold green]Forecast complete![/bold green]")


def _display_forecast_summary(forecast_df: pd.DataFrame, tickers: list):
    """Display forecast summary table."""
    table = Table(title="Expected Returns Forecast")
    table.add_column("Ticker", style="cyan")
    table.add_column("Expected Return", style="green")
    table.add_column("Uncertainty", style="yellow")

    # Sort by expected return
    sorted_df = forecast_df.sort_values("expected_return", ascending=False)

    for _, row in sorted_df.iterrows():
        exp_ret = row["expected_return"]
        unc = row["uncertainty"]

        # Format with color based on sign
        ret_str = f"{exp_ret:.2%}"
        if exp_ret < 0:
            ret_str = f"[red]{ret_str}[/red]"

        table.add_row(
            row["ticker"],
            ret_str,
            f"{unc:.2%}",
        )

    console.print(table)
