"""
Ingest command implementation for Portfolio Predict CLI.

Fetches data from configured providers and stores in DuckDB.
"""

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from engine.config.loader import load_config
from engine.providers.price_provider import CompositePriceProvider
from engine.providers.polymarket_provider import PolymarketProvider
from engine.storage.duckdb_store import DuckDBStore

console = Console()


def run_ingest(ctx, source: str, start_date, end_date, full_refresh: bool):
    """Ingest data from configured providers."""
    # Load configuration
    if ctx.config_path and ctx.config_path.exists():
        config = load_config(ctx.config_path)
    else:
        console.print("[red]No configuration found. Run 'pp init' first.[/red]")
        return

    project_root = ctx.project_root or Path.cwd()

    # Determine date range
    if end_date:
        end = end_date.date()
    else:
        end = date.today()

    if start_date:
        start = start_date.date()
    elif config.start_date:
        start = config.start_date
    else:
        start = end - timedelta(days=3 * 365)  # Default 3 years

    console.print(f"Date range: [cyan]{start}[/cyan] to [cyan]{end}[/cyan]")

    if ctx.dry_run:
        console.print("[yellow]Dry run - no data will be fetched[/yellow]")
        console.print(f"Would fetch data for: {config.universe.tickers}")
        return

    # Initialize storage
    db_path = project_root / config.storage.data_dir / config.storage.db_name
    store = DuckDBStore(db_path)
    store.initialize()

    # Ingest prices
    if source in ["prices", "all"]:
        _ingest_prices(store, config, start, end, full_refresh, ctx.verbose)

    # Ingest Polymarket data
    if source in ["polymarket", "all"]:
        _ingest_polymarket(store, config, start, end, full_refresh, ctx.verbose)

    console.print("\n[bold green]Ingestion complete![/bold green]")


def _ingest_prices(store: DuckDBStore, config, start: date, end: date, full_refresh: bool, verbose: bool):
    """Ingest price data."""
    tickers = config.universe.tickers

    if not tickers:
        console.print("[yellow]No tickers configured[/yellow]")
        return

    console.print(f"\nFetching prices for {len(tickers)} tickers...")

    provider = CompositePriceProvider()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Fetching prices...", total=None)

        if full_refresh:
            # Fetch all data
            df = provider.fetch(tickers, start, end)
        else:
            # Incremental: check last dates
            last_dates = {}
            for ticker in tickers:
                last_date = store.get_last_price_date(ticker)
                if last_date:
                    last_dates[ticker] = last_date

            df = provider.fetch_incremental(tickers, last_dates, end)

        progress.update(task, description="Storing prices...")

        if not df.empty:
            rows = store.upsert_prices(df)
            console.print(f"Stored [green]{rows}[/green] price records")
        else:
            console.print("[yellow]No new price data[/yellow]")


def _ingest_polymarket(store: DuckDBStore, config, start: date, end: date, full_refresh: bool, verbose: bool):
    """Ingest Polymarket data."""
    market_ids = config.polymarket.market_ids

    if not market_ids and not config.polymarket.auto_mapping.enabled:
        console.print("[yellow]No Polymarket markets configured[/yellow]")
        return

    console.print("\nFetching Polymarket data...")

    with PolymarketProvider() as provider:
        # If auto-mapping is enabled, discover markets
        if config.polymarket.auto_mapping.enabled and not market_ids:
            console.print("Discovering relevant markets...")
            markets = provider.fetch_markets(
                categories=config.polymarket.categories,
                active_only=True,
                limit=50,
            )

            # Filter by volume
            markets = [m for m in markets if m.get("total_volume", 0) >= config.polymarket.min_volume]

            market_ids = [m["market_id"] for m in markets]
            console.print(f"Found {len(market_ids)} relevant markets")

            # Store market metadata
            for market in markets:
                store.upsert_polymarket_market(market["market_id"], market)

        if not market_ids:
            console.print("[yellow]No markets found[/yellow]")
            return

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Fetching market prices...", total=len(market_ids))

            all_prices = []

            for market_id in market_ids:
                try:
                    df = provider.fetch_prices(market_id, start, end)
                    if not df.empty:
                        all_prices.append(df)
                except Exception as e:
                    if verbose:
                        console.print(f"[yellow]Failed to fetch {market_id}: {e}[/yellow]")

                progress.advance(task)

            if all_prices:
                import pandas as pd
                combined = pd.concat(all_prices, ignore_index=True)
                rows = store.upsert_polymarket_prices(combined)
                console.print(f"Stored [green]{rows}[/green] Polymarket records")
            else:
                console.print("[yellow]No Polymarket price data[/yellow]")
