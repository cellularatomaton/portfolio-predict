"""
Optimize command implementation for Portfolio Predict CLI.

Produces optimal portfolio weights given forecasts and constraints.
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
from engine.optimizer.constraints import PortfolioConstraints
from engine.optimizer.mean_variance import MeanVarianceOptimizer
from engine.optimizer.max_sharpe import MaxSharpeOptimizer
from engine.storage.duckdb_store import DuckDBStore
from engine.storage.manifest import ManifestManager

console = Console()


def run_optimize(ctx, optimizer: str, max_weight: float, risk_aversion: float, run_id: Optional[str]):
    """Optimize portfolio weights."""
    # Load configuration
    if ctx.config_path and ctx.config_path.exists():
        config = load_config(ctx.config_path)
    else:
        console.print("[red]No configuration found. Run 'pp init' first.[/red]")
        return

    project_root = ctx.project_root or Path.cwd()

    console.print(f"Optimizing with [cyan]{optimizer}[/cyan]")
    console.print(f"Max weight: {max_weight:.0%}, Risk aversion: {risk_aversion}")

    if ctx.dry_run:
        console.print("[yellow]Dry run - no optimization will be performed[/yellow]")
        return

    # Initialize storage
    db_path = project_root / config.storage.data_dir / config.storage.db_name
    store = DuckDBStore(db_path)

    # Find forecast run
    manifest_manager = ManifestManager(project_root / config.storage.runs_dir)

    if run_id:
        forecast_manifest = manifest_manager.load(run_id)
    else:
        # Find latest forecast run
        runs = manifest_manager.list_runs(status="completed", tags=["forecast"])
        if not runs:
            console.print("[red]No forecast runs found. Run 'pp forecast' first.[/red]")
            return
        forecast_manifest = runs[0]
        run_id = forecast_manifest.run_id

    console.print(f"Using forecast run: [cyan]{run_id}[/cyan]")

    tickers = config.universe.tickers

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Loading forecasts...", total=None)

        # Get forecasts
        forecasts = store.get_forecasts(run_id)

        if forecasts.empty:
            console.print("[red]No forecasts found for run[/red]")
            return

        # Get latest forecast date
        latest_date = forecasts["date"].max()
        latest_forecasts = forecasts[forecasts["date"] == latest_date]

        # Build mu vector
        mu = np.zeros(len(tickers))
        for i, ticker in enumerate(tickers):
            ticker_forecast = latest_forecasts[latest_forecasts["ticker"] == ticker]
            if not ticker_forecast.empty:
                mu[i] = ticker_forecast["expected_return"].iloc[0]

        progress.update(task, description="Loading covariance...")

        # Get covariance
        cov = store.get_covariance(run_id, latest_date, tickers)

        if cov.sum() == 0:
            console.print("[red]No covariance data found[/red]")
            return

        progress.update(task, description="Optimizing...")

        # Build constraints
        constraints = PortfolioConstraints(
            fully_invested=config.optimizer.constraints.fully_invested,
            long_only=config.optimizer.constraints.long_only,
            max_weight=max_weight,
            min_weight=config.optimizer.constraints.min_weight,
            sector_caps=config.optimizer.constraints.sector_caps,
            max_turnover=config.optimizer.constraints.max_turnover,
        )

        # Build sector map
        sector_map = {}
        for sector, sector_tickers in config.universe.sectors.items():
            for t in sector_tickers:
                sector_map[t] = sector

        # Get previous weights if available
        prev_weights = None
        prev_weights_df = store.get_latest_weights(run_id)
        if not prev_weights_df.empty:
            prev_weights = np.zeros(len(tickers))
            for i, ticker in enumerate(tickers):
                ticker_weight = prev_weights_df[prev_weights_df["ticker"] == ticker]
                if not ticker_weight.empty:
                    prev_weights[i] = ticker_weight["weight"].iloc[0]

        # Create optimizer
        if optimizer == "mean_variance":
            opt = MeanVarianceOptimizer(
                risk_aversion=risk_aversion,
                risk_free_rate=config.optimizer.risk_free_rate,
                transaction_cost=config.optimizer.transaction_cost,
            )
        else:
            opt = MaxSharpeOptimizer(
                risk_free_rate=config.optimizer.risk_free_rate,
                transaction_cost=config.optimizer.transaction_cost,
            )

        # Optimize
        result = opt.optimize(
            mu=mu,
            cov=cov,
            tickers=tickers,
            constraints=constraints,
            prev_weights=prev_weights,
            sector_map=sector_map,
        )

        if not result.success:
            console.print(f"[red]Optimization failed: {result.solver_status}[/red]")
            return

        progress.update(task, description="Storing weights...")

        # Create new run for optimization
        opt_manifest = manifest_manager.create(
            name=f"optimize_{date.today()}",
            description=f"Portfolio optimization using {optimizer}",
            tags=["optimize", optimizer],
        )
        opt_manifest.start()

        # Store weights
        weights_df = pd.DataFrame({
            "date": [date.today()] * len(tickers),
            "ticker": tickers,
            "weight": result.weights,
            "prev_weight": prev_weights if prev_weights is not None else [0] * len(tickers),
            "turnover": np.abs(result.weights - (prev_weights if prev_weights is not None else np.zeros(len(tickers)))),
        })

        store.upsert_weights(weights_df, opt_manifest.run_id)

        # Update manifest
        opt_manifest.log_metric("sharpe_ratio", result.sharpe_ratio)
        opt_manifest.log_metric("annualized_return", result.expected_return)
        opt_manifest.log_metric("annualized_volatility", result.expected_volatility)
        if result.turnover is not None:
            opt_manifest.log_metric("avg_turnover", result.turnover)

        opt_manifest.complete()
        manifest_manager.save(opt_manifest)

    # Display results
    _display_optimization_results(result, tickers, sector_map)

    console.print(f"\nRun ID: [cyan]{opt_manifest.run_id}[/cyan]")
    console.print("[bold green]Optimization complete![/bold green]")


def _display_optimization_results(result, tickers: list, sector_map: dict):
    """Display optimization results."""
    # Weights table
    table = Table(title="Optimal Portfolio Weights")
    table.add_column("Ticker", style="cyan")
    table.add_column("Weight", style="green")
    table.add_column("Sector", style="yellow")

    # Sort by weight
    sorted_indices = np.argsort(result.weights)[::-1]

    for i in sorted_indices:
        weight = result.weights[i]
        if weight < 0.001:
            continue

        ticker = tickers[i]
        sector = sector_map.get(ticker, "other")

        table.add_row(
            ticker,
            f"{weight:.1%}",
            sector,
        )

    console.print(table)

    # Summary
    console.print("\n[bold]Portfolio Metrics:[/bold]")
    console.print(f"  Expected Return: [green]{result.expected_return:.2%}[/green] (annualized)")
    console.print(f"  Expected Volatility: [yellow]{result.expected_volatility:.2%}[/yellow] (annualized)")
    console.print(f"  Sharpe Ratio: [cyan]{result.sharpe_ratio:.2f}[/cyan]")
    console.print(f"  Active Positions: {result.active_positions}")
    console.print(f"  Concentration (HHI): {result.concentration:.3f}")

    if result.turnover is not None:
        console.print(f"  Turnover: {result.turnover:.1%}")
