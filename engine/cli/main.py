"""
CLI entry point for Portfolio Predict.

Provides the main Click group and global options.
"""

import sys
from pathlib import Path
from typing import Optional

import click
from rich.console import Console

from engine import __version__

console = Console()


class Context:
    """CLI context object for shared state."""

    def __init__(self):
        self.config_path: Optional[Path] = None
        self.project_root: Optional[Path] = None
        self.verbose: bool = False
        self.dry_run: bool = False

    def find_project_root(self) -> Optional[Path]:
        """Find project root by looking for config file or .pp marker."""
        cwd = Path.cwd()

        # Look for markers
        markers = ["portfolio.yaml", "config.yaml", ".pp", "pyproject.toml"]

        for path in [cwd] + list(cwd.parents):
            for marker in markers:
                if (path / marker).exists():
                    return path

        return cwd


pass_context = click.make_pass_decorator(Context, ensure=True)


@click.group()
@click.option(
    "-c", "--config",
    type=click.Path(exists=False),
    help="Path to configuration file",
)
@click.option(
    "-v", "--verbose",
    is_flag=True,
    help="Enable verbose output",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Show what would be done without executing",
)
@click.version_option(version=__version__, prog_name="portfolio-predict")
@pass_context
def cli(ctx: Context, config: Optional[str], verbose: bool, dry_run: bool):
    """Portfolio Predict - Polymarket-driven portfolio optimization.

    A cross-platform portfolio optimizer using prediction market signals
    for sector allocation.
    """
    ctx.verbose = verbose
    ctx.dry_run = dry_run

    if config:
        ctx.config_path = Path(config)
    else:
        # Try to find config in project root
        ctx.project_root = ctx.find_project_root()
        for name in ["portfolio.yaml", "config.yaml"]:
            path = ctx.project_root / name
            if path.exists():
                ctx.config_path = path
                break


@cli.command()
@click.argument("project_name", required=False)
@click.option(
    "--tickers", "-t",
    default="SPY,QQQ,IWM,EFA,TLT,LQD,GLD,VNQ,XLE,XLF",
    help="Comma-separated list of tickers",
)
@click.option(
    "--template",
    type=click.Choice(["default", "minimal", "advanced"]),
    default="default",
    help="Configuration template",
)
@pass_context
def init(ctx: Context, project_name: Optional[str], tickers: str, template: str):
    """Initialize a new portfolio project.

    Creates project structure, default configuration, and DuckDB schema.
    """
    from engine.cli.init_cmd import run_init
    run_init(ctx, project_name, tickers, template)


@cli.command()
@click.option(
    "--source", "-s",
    type=click.Choice(["prices", "polymarket", "all"]),
    default="all",
    help="Data source to ingest",
)
@click.option(
    "--start-date",
    type=click.DateTime(formats=["%Y-%m-%d"]),
    help="Start date for data fetch",
)
@click.option(
    "--end-date",
    type=click.DateTime(formats=["%Y-%m-%d"]),
    help="End date for data fetch",
)
@click.option(
    "--full-refresh",
    is_flag=True,
    help="Fetch all data instead of incremental",
)
@pass_context
def ingest(ctx: Context, source: str, start_date, end_date, full_refresh: bool):
    """Ingest data from configured providers.

    Fetches price data and Polymarket signals, storing in DuckDB.
    """
    from engine.cli.ingest_cmd import run_ingest
    run_ingest(ctx, source, start_date, end_date, full_refresh)


@cli.command()
@click.option(
    "--start-date",
    type=click.DateTime(formats=["%Y-%m-%d"]),
    help="Start date for feature computation",
)
@click.option(
    "--end-date",
    type=click.DateTime(formats=["%Y-%m-%d"]),
    help="End date for feature computation",
)
@click.option(
    "--features", "-f",
    multiple=True,
    help="Specific features to compute (default: all)",
)
@pass_context
def features(ctx: Context, start_date, end_date, features):
    """Build feature tables.

    Computes Polymarket and instrument features with leakage prevention.
    """
    from engine.cli.features_cmd import run_features
    run_features(ctx, start_date, end_date, list(features))


@cli.command()
@click.option(
    "--model", "-m",
    type=click.Choice(["ridge", "elastic_net", "rolling_corr"]),
    default="ridge",
    help="Model type to train",
)
@click.option(
    "--horizon",
    type=int,
    default=60,
    help="Forecast horizon in trading days",
)
@click.option(
    "--backtest/--no-backtest",
    default=True,
    help="Run walk-forward backtest",
)
@pass_context
def train(ctx: Context, model: str, horizon: int, backtest: bool):
    """Train prediction model.

    Trains the specified model using walk-forward cross-validation.
    """
    from engine.cli.train_cmd import run_train
    run_train(ctx, model, horizon, backtest)


@cli.command()
@click.option(
    "--model-version",
    help="Specific model version to use (default: latest)",
)
@click.option(
    "--as-of-date",
    type=click.DateTime(formats=["%Y-%m-%d"]),
    help="As-of date for forecast",
)
@pass_context
def forecast(ctx: Context, model_version: Optional[str], as_of_date):
    """Generate return forecasts.

    Produces expected return (mu) and covariance (Sigma) estimates.
    """
    from engine.cli.forecast_cmd import run_forecast
    run_forecast(ctx, model_version, as_of_date)


@cli.command()
@click.option(
    "--optimizer", "-o",
    type=click.Choice(["mean_variance", "max_sharpe"]),
    default="mean_variance",
    help="Optimization method",
)
@click.option(
    "--max-weight",
    type=float,
    default=0.20,
    help="Maximum weight per asset",
)
@click.option(
    "--risk-aversion",
    type=float,
    default=2.5,
    help="Risk aversion parameter (lambda)",
)
@click.option(
    "--run-id",
    help="Specific run ID to use for forecasts",
)
@pass_context
def optimize(ctx: Context, optimizer: str, max_weight: float, risk_aversion: float, run_id: Optional[str]):
    """Optimize portfolio weights.

    Produces optimal weights given forecasts and constraints.
    """
    from engine.cli.optimize_cmd import run_optimize
    run_optimize(ctx, optimizer, max_weight, risk_aversion, run_id)


@cli.command()
@click.option(
    "--format", "-f",
    type=click.Choice(["markdown", "html", "both"]),
    default="both",
    help="Report format",
)
@click.option(
    "--output", "-o",
    type=click.Path(),
    help="Output path (default: reports/)",
)
@click.option(
    "--run-id",
    help="Specific run ID to report on",
)
@pass_context
def report(ctx: Context, format: str, output: Optional[str], run_id: Optional[str]):
    """Generate performance report.

    Creates markdown and/or HTML reports with charts and metrics.
    """
    from engine.cli.report_cmd import run_report
    run_report(ctx, format, output, run_id)


@cli.command()
@pass_context
def status(ctx: Context):
    """Show project status.

    Displays data freshness, model status, and recent runs.
    """
    from engine.cli.status_cmd import run_status
    run_status(ctx)


@cli.command()
@click.option(
    "--run-id",
    help="Run ID to show (default: latest)",
)
@pass_context
def weights(ctx: Context, run_id: Optional[str]):
    """Display current portfolio weights.

    Shows the latest optimized weights with sector breakdown.
    """
    from engine.cli.weights_cmd import run_weights
    run_weights(ctx, run_id)


if __name__ == "__main__":
    cli()
