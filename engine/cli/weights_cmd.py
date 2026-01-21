"""
Weights command implementation for Portfolio Predict CLI.

Displays current portfolio weights with sector breakdown.
"""

from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.table import Table

from engine.config.loader import load_config
from engine.storage.duckdb_store import DuckDBStore
from engine.storage.manifest import ManifestManager

console = Console()


def run_weights(ctx, run_id: Optional[str]):
    """Display current portfolio weights."""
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

    # Find run
    manifest_manager = ManifestManager(project_root / config.storage.runs_dir)

    if run_id:
        manifest = manifest_manager.load(run_id)
    else:
        # Find latest optimize run
        runs = manifest_manager.list_runs(status="completed", tags=["optimize"])
        if not runs:
            console.print("[yellow]No optimization runs found. Run 'pp optimize' first.[/yellow]")
            return
        manifest = runs[0]
        run_id = manifest.run_id

    console.print(f"Portfolio weights for run: [cyan]{run_id}[/cyan]")

    # Get weights
    weights = store.get_weights(run_id)

    if weights.empty:
        console.print("[red]No weights found for run[/red]")
        return

    # Get latest weights
    latest_date = weights["date"].max()
    latest_weights = weights[weights["date"] == latest_date].sort_values("weight", ascending=False)

    console.print(f"As of: [cyan]{latest_date}[/cyan]\n")

    # Build sector map
    sector_map = {}
    for sector, sector_tickers in config.universe.sectors.items():
        for t in sector_tickers:
            sector_map[t] = sector

    # Display weights table
    table = Table(title="Portfolio Weights")
    table.add_column("Ticker", style="cyan")
    table.add_column("Weight", justify="right", style="green")
    table.add_column("Sector", style="yellow")
    table.add_column("Change", justify="right")

    total_weight = 0
    for _, row in latest_weights.iterrows():
        weight = row["weight"]
        if weight < 0.001:
            continue

        total_weight += weight
        ticker = row["ticker"]
        sector = sector_map.get(ticker, "other")

        # Calculate change from previous
        prev_weight = row.get("prev_weight", 0)
        change = weight - prev_weight

        if change > 0.001:
            change_str = f"[green]+{change:.1%}[/green]"
        elif change < -0.001:
            change_str = f"[red]{change:.1%}[/red]"
        else:
            change_str = "-"

        table.add_row(
            ticker,
            f"{weight:.1%}",
            sector,
            change_str,
        )

    console.print(table)

    # Summary
    console.print(f"\nTotal weight: {total_weight:.1%}")
    console.print(f"Active positions: {len(latest_weights[latest_weights['weight'] >= 0.001])}")

    # Sector breakdown
    console.print("\n[bold]Sector Breakdown[/bold]")

    sector_weights = {}
    for _, row in latest_weights.iterrows():
        sector = sector_map.get(row["ticker"], "other")
        sector_weights[sector] = sector_weights.get(sector, 0) + row["weight"]

    sector_table = Table()
    sector_table.add_column("Sector", style="cyan")
    sector_table.add_column("Weight", justify="right", style="green")
    sector_table.add_column("Bar")

    for sector, weight in sorted(sector_weights.items(), key=lambda x: -x[1]):
        if weight < 0.001:
            continue

        # Simple bar chart
        bar_length = int(weight * 40)
        bar = "█" * bar_length

        sector_table.add_row(
            sector,
            f"{weight:.1%}",
            f"[blue]{bar}[/blue]",
        )

    console.print(sector_table)

    # Metrics from manifest
    if manifest.metrics:
        metrics = manifest.metrics.to_dict()
        if metrics:
            console.print("\n[bold]Portfolio Metrics[/bold]")
            if "sharpe_ratio" in metrics:
                console.print(f"  Sharpe Ratio: [cyan]{metrics['sharpe_ratio']:.2f}[/cyan]")
            if "annualized_return" in metrics:
                console.print(f"  Expected Return: [green]{metrics['annualized_return']:.2%}[/green]")
            if "annualized_volatility" in metrics:
                console.print(f"  Expected Volatility: [yellow]{metrics['annualized_volatility']:.2%}[/yellow]")
