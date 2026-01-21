"""
Status command implementation for Portfolio Predict CLI.

Displays project status including data freshness, model status, and recent runs.
"""

from pathlib import Path

from rich.console import Console
from rich.table import Table

from engine.config.loader import load_config
from engine.storage.duckdb_store import DuckDBStore
from engine.storage.manifest import ManifestManager
from engine.models.artifacts import ArtifactManager

console = Console()


def run_status(ctx):
    """Show project status."""
    # Load configuration
    if ctx.config_path and ctx.config_path.exists():
        config = load_config(ctx.config_path)
        console.print(f"Project: [cyan]{ctx.project_root or Path.cwd()}[/cyan]")
        console.print(f"Config: [cyan]{ctx.config_path}[/cyan]")
    else:
        console.print("[yellow]No configuration found. Run 'pp init' first.[/yellow]")
        return

    project_root = ctx.project_root or Path.cwd()

    # Initialize storage
    db_path = project_root / config.storage.data_dir / config.storage.db_name

    if not db_path.exists():
        console.print("[yellow]Database not initialized. Run 'pp init' first.[/yellow]")
        return

    store = DuckDBStore(db_path)

    console.print("\n[bold]Data Status[/bold]")

    # Price data status
    price_min, price_max = store.get_date_range("prices")
    if price_min:
        console.print(f"  Prices: {price_min} to {price_max}")

        # Count by ticker
        with store.connection() as conn:
            ticker_counts = conn.execute(
                "SELECT ticker, COUNT(*) as cnt FROM prices GROUP BY ticker"
            ).fetchdf()
        console.print(f"  Tickers with data: {len(ticker_counts)}")
    else:
        console.print("  Prices: [yellow]No data[/yellow]")

    # Polymarket data status
    with store.connection() as conn:
        pm_count = conn.execute(
            "SELECT COUNT(DISTINCT market_id) FROM polymarket_prices"
        ).fetchone()[0]

    if pm_count:
        console.print(f"  Polymarket markets: {pm_count}")
    else:
        console.print("  Polymarket: [yellow]No data[/yellow]")

    # Features status
    feat_min, feat_max = store.get_date_range("features")
    if feat_min:
        console.print(f"  Features: {feat_min} to {feat_max}")

        with store.connection() as conn:
            feature_count = conn.execute(
                "SELECT COUNT(DISTINCT feature_name) FROM features"
            ).fetchone()[0]
        console.print(f"  Feature columns: {feature_count}")
    else:
        console.print("  Features: [yellow]Not computed[/yellow]")

    # Model status
    console.print("\n[bold]Model Status[/bold]")
    artifact_manager = ArtifactManager(project_root / config.storage.models_dir)
    artifacts = artifact_manager.list_artifacts(limit=5)

    if artifacts:
        table = Table(show_header=True)
        table.add_column("Model")
        table.add_column("Version")
        table.add_column("Created")
        table.add_column("Latest")

        for art in artifacts[:5]:
            table.add_row(
                art["model_name"],
                art["version"],
                art["created_at"][:16] if art["created_at"] else "-",
                "✓" if art.get("is_latest") else "",
            )

        console.print(table)
    else:
        console.print("  [yellow]No trained models[/yellow]")

    # Recent runs
    console.print("\n[bold]Recent Runs[/bold]")
    manifest_manager = ManifestManager(project_root / config.storage.runs_dir)
    runs = manifest_manager.list_runs(limit=5)

    if runs:
        table = Table(show_header=True)
        table.add_column("Run ID")
        table.add_column("Name")
        table.add_column("Status")
        table.add_column("Started")

        for run in runs:
            status_color = {
                "completed": "green",
                "running": "yellow",
                "failed": "red",
            }.get(run.status, "white")

            table.add_row(
                run.run_id,
                run.name or "-",
                f"[{status_color}]{run.status}[/{status_color}]",
                run.started_at.strftime("%Y-%m-%d %H:%M") if run.started_at else "-",
            )

        console.print(table)
    else:
        console.print("  [yellow]No runs recorded[/yellow]")

    # Configuration summary
    console.print("\n[bold]Configuration Summary[/bold]")
    console.print(f"  Universe: {len(config.universe.tickers)} tickers")
    console.print(f"  Rebalancing: {config.rebalancing.cadence.value if hasattr(config.rebalancing.cadence, 'value') else config.rebalancing.cadence}")
    console.print(f"  Model: {config.model.type.value if hasattr(config.model.type, 'value') else config.model.type}")
    console.print(f"  Optimizer: {config.optimizer.type.value if hasattr(config.optimizer.type, 'value') else config.optimizer.type}")
