"""
Train command implementation for Portfolio Predict CLI.

Trains prediction models using walk-forward cross-validation.
"""

from pathlib import Path
from typing import Optional

import pandas as pd
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from engine.backtest.walk_forward import BacktestConfig, WalkForwardBacktest
from engine.config.loader import load_config
from engine.models.artifacts import ArtifactManager
from engine.models.registry import get_model
from engine.storage.duckdb_store import DuckDBStore
from engine.storage.manifest import ManifestManager, RunManifest

console = Console()


def run_train(ctx, model: str, horizon: int, backtest: bool):
    """Train prediction model."""
    # Load configuration
    if ctx.config_path and ctx.config_path.exists():
        config = load_config(ctx.config_path)
    else:
        console.print("[red]No configuration found. Run 'pp init' first.[/red]")
        return

    project_root = ctx.project_root or Path.cwd()

    console.print(f"Training [cyan]{model}[/cyan] model with {horizon}-day horizon")

    if ctx.dry_run:
        console.print("[yellow]Dry run - no model will be trained[/yellow]")
        return

    # Initialize storage
    db_path = project_root / config.storage.data_dir / config.storage.db_name
    store = DuckDBStore(db_path)

    # Get features
    features_df = store.get_features(as_wide=True)

    if features_df.empty:
        console.print("[red]No features found. Run 'pp features' first.[/red]")
        return

    # Separate features and targets
    target_col = "target"
    if target_col not in features_df.columns:
        console.print("[red]No target column found in features[/red]")
        return

    feature_cols = [c for c in features_df.columns
                   if c not in ["date", "ticker", target_col] and c.startswith("inst_")]

    if not feature_cols:
        console.print("[red]No feature columns found[/red]")
        return

    console.print(f"Using {len(feature_cols)} features")

    # Prepare data
    X = features_df[["date", "ticker"] + feature_cols].copy()
    y = features_df["target"]

    # Remove rows with missing target
    valid_idx = ~y.isna()
    X = X[valid_idx]
    y = y[valid_idx]

    console.print(f"Training samples: {len(y)}")

    # Create model
    model_instance = get_model(model, horizon=horizon)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        if backtest:
            task = progress.add_task("Running walk-forward backtest...", total=None)

            # Create targets DataFrame
            targets_df = pd.DataFrame({
                "date": X["date"],
                "ticker": X["ticker"],
                "target": y,
            })

            # Run backtest
            bt_config = BacktestConfig(
                min_train_days=config.model.min_train_days,
                test_days=63,
                step_days=63,
            )

            backtest_runner = WalkForwardBacktest(model_instance, bt_config)

            # Features need to be in right format
            feature_df = X.copy()

            result = backtest_runner.run(feature_df, targets_df, config.universe.tickers)

            progress.update(task, description="Backtest complete")

            # Display results
            _display_backtest_results(result)

        else:
            task = progress.add_task("Training model...", total=None)

            # Train on all data
            X_train = X[feature_cols]
            model_instance.fit(X_train, y)

            progress.update(task, description="Training complete")

        # Save model artifact
        progress.update(task, description="Saving model...")

        artifact_manager = ArtifactManager(project_root / config.storage.models_dir)

        training_metadata = {
            "n_samples": len(y),
            "n_features": len(feature_cols),
            "feature_names": feature_cols,
            "horizon": horizon,
        }

        if backtest:
            training_metadata["backtest_metrics"] = result.aggregate_metrics

        artifact = model_instance.create_artifact(training_metadata)
        artifact_path = artifact_manager.save(artifact)

        console.print(f"\nModel saved: [green]{artifact_path}[/green]")

    # Create run manifest
    manifest_manager = ManifestManager(project_root / config.storage.runs_dir)
    manifest = manifest_manager.create(
        name=f"train_{model}",
        description=f"Training {model} model",
        tags=["train", model],
    )
    manifest.start()

    if backtest:
        manifest.log_metric("sharpe_ratio", result.aggregate_metrics.get("information_coefficient", 0))
        manifest.log_metric("model_ic", result.aggregate_metrics.get("information_coefficient", 0))
        manifest.log_metric("model_hit_rate", result.aggregate_metrics.get("hit_rate", 0))

    manifest.add_artifact("model", str(artifact_path))
    manifest.complete()
    manifest_manager.save(manifest)

    console.print(f"Run ID: [cyan]{manifest.run_id}[/cyan]")
    console.print("\n[bold green]Training complete![/bold green]")


def _display_backtest_results(result):
    """Display backtest results in a table."""
    metrics = result.aggregate_metrics

    table = Table(title="Walk-Forward Backtest Results")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Information Coefficient", f"{metrics.get('information_coefficient', 0):.4f}")
    table.add_row("Hit Rate", f"{metrics.get('hit_rate', 0):.2%}")
    table.add_row("R² Score", f"{metrics.get('r2_score', 0):.4f}")
    table.add_row("RMSE", f"{metrics.get('rmse', 0):.4f}")
    table.add_row("Number of Windows", str(metrics.get('n_windows', 0)))
    table.add_row("Total Predictions", str(metrics.get('n_predictions', 0)))

    console.print(table)
