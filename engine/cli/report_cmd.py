"""
Report command implementation for Portfolio Predict CLI.

Generates markdown and HTML reports with performance metrics and charts.
"""

from datetime import date
from pathlib import Path
from typing import Optional

from rich.console import Console

from engine.config.loader import load_config
from engine.storage.duckdb_store import DuckDBStore
from engine.storage.manifest import ManifestManager

console = Console()


def run_report(ctx, format: str, output: Optional[str], run_id: Optional[str]):
    """Generate performance report."""
    # Load configuration
    if ctx.config_path and ctx.config_path.exists():
        config = load_config(ctx.config_path)
    else:
        console.print("[red]No configuration found. Run 'pp init' first.[/red]")
        return

    project_root = ctx.project_root or Path.cwd()

    # Determine output directory
    if output:
        output_dir = Path(output)
    else:
        output_dir = project_root / "reports"

    output_dir.mkdir(parents=True, exist_ok=True)

    if ctx.dry_run:
        console.print("[yellow]Dry run - no report will be generated[/yellow]")
        return

    # Initialize storage
    db_path = project_root / config.storage.data_dir / config.storage.db_name
    store = DuckDBStore(db_path)

    # Find optimization run
    manifest_manager = ManifestManager(project_root / config.storage.runs_dir)

    if run_id:
        manifest = manifest_manager.load(run_id)
    else:
        # Find latest optimize run
        runs = manifest_manager.list_runs(status="completed", tags=["optimize"])
        if not runs:
            console.print("[red]No optimization runs found. Run 'pp optimize' first.[/red]")
            return
        manifest = runs[0]
        run_id = manifest.run_id

    console.print(f"Generating report for run: [cyan]{run_id}[/cyan]")

    # Gather data
    weights = store.get_weights(run_id)

    if weights.empty:
        console.print("[red]No weights found for run[/red]")
        return

    # Get metrics from manifest
    metrics = manifest.metrics.to_dict()

    # Generate report content
    report_date = date.today().isoformat()

    if format in ["markdown", "both"]:
        md_content = _generate_markdown_report(
            run_id, manifest, weights, metrics, config
        )
        md_path = output_dir / f"report_{run_id}.md"
        md_path.write_text(md_content)
        console.print(f"Generated: [green]{md_path}[/green]")

    if format in ["html", "both"]:
        html_content = _generate_html_report(
            run_id, manifest, weights, metrics, config
        )
        html_path = output_dir / f"report_{run_id}.html"
        html_path.write_text(html_content)
        console.print(f"Generated: [green]{html_path}[/green]")

    console.print("\n[bold green]Report generation complete![/bold green]")


def _generate_markdown_report(run_id: str, manifest, weights, metrics: dict, config) -> str:
    """Generate markdown report content."""
    lines = [
        f"# Portfolio Report - {run_id}",
        "",
        f"**Generated:** {date.today().isoformat()}",
        f"**Status:** {manifest.status}",
        "",
        "## Summary",
        "",
    ]

    # Metrics
    if metrics:
        lines.append("### Performance Metrics")
        lines.append("")
        lines.append("| Metric | Value |")
        lines.append("|--------|-------|")

        metric_labels = {
            "sharpe_ratio": "Sharpe Ratio",
            "annualized_return": "Annualized Return",
            "annualized_volatility": "Annualized Volatility",
            "max_drawdown": "Max Drawdown",
            "avg_turnover": "Avg Turnover",
        }

        for key, label in metric_labels.items():
            if key in metrics:
                value = metrics[key]
                if "return" in key or "volatility" in key or "drawdown" in key or "turnover" in key:
                    lines.append(f"| {label} | {value:.2%} |")
                else:
                    lines.append(f"| {label} | {value:.2f} |")

        lines.append("")

    # Weights
    lines.append("### Portfolio Weights")
    lines.append("")
    lines.append("| Ticker | Weight |")
    lines.append("|--------|--------|")

    # Get latest weights
    latest_date = weights["date"].max()
    latest_weights = weights[weights["date"] == latest_date].sort_values("weight", ascending=False)

    for _, row in latest_weights.iterrows():
        if row["weight"] >= 0.001:
            lines.append(f"| {row['ticker']} | {row['weight']:.1%} |")

    lines.append("")

    # Configuration
    lines.append("## Configuration")
    lines.append("")
    lines.append(f"- **Universe:** {len(config.universe.tickers)} assets")
    lines.append(f"- **Rebalancing:** {config.rebalancing.cadence.value}")
    lines.append(f"- **Model:** {config.model.type.value if hasattr(config.model.type, 'value') else config.model.type}")
    lines.append(f"- **Optimizer:** {config.optimizer.type.value if hasattr(config.optimizer.type, 'value') else config.optimizer.type}")
    lines.append("")

    return "\n".join(lines)


def _generate_html_report(run_id: str, manifest, weights, metrics: dict, config) -> str:
    """Generate HTML report content."""
    # Get latest weights
    latest_date = weights["date"].max()
    latest_weights = weights[weights["date"] == latest_date].sort_values("weight", ascending=False)

    weights_rows = ""
    for _, row in latest_weights.iterrows():
        if row["weight"] >= 0.001:
            weights_rows += f"<tr><td>{row['ticker']}</td><td>{row['weight']:.1%}</td></tr>\n"

    metrics_rows = ""
    metric_labels = {
        "sharpe_ratio": ("Sharpe Ratio", False),
        "annualized_return": ("Annualized Return", True),
        "annualized_volatility": ("Annualized Volatility", True),
        "max_drawdown": ("Max Drawdown", True),
        "avg_turnover": ("Avg Turnover", True),
    }

    for key, (label, is_pct) in metric_labels.items():
        if key in metrics:
            value = metrics[key]
            formatted = f"{value:.2%}" if is_pct else f"{value:.2f}"
            metrics_rows += f"<tr><td>{label}</td><td>{formatted}</td></tr>\n"

    html = f"""<!DOCTYPE html>
<html>
<head>
    <title>Portfolio Report - {run_id}</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 40px; }}
        h1 {{ color: #333; }}
        h2 {{ color: #666; border-bottom: 1px solid #ddd; padding-bottom: 10px; }}
        table {{ border-collapse: collapse; width: 100%; max-width: 600px; margin: 20px 0; }}
        th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }}
        th {{ background-color: #f5f5f5; }}
        .metric-value {{ font-weight: bold; color: #2196F3; }}
        .meta {{ color: #888; font-size: 0.9em; }}
    </style>
</head>
<body>
    <h1>Portfolio Report</h1>
    <p class="meta">Run ID: {run_id} | Generated: {date.today().isoformat()}</p>

    <h2>Performance Metrics</h2>
    <table>
        <tr><th>Metric</th><th>Value</th></tr>
        {metrics_rows}
    </table>

    <h2>Portfolio Weights</h2>
    <table>
        <tr><th>Ticker</th><th>Weight</th></tr>
        {weights_rows}
    </table>

    <h2>Configuration</h2>
    <ul>
        <li><strong>Universe:</strong> {len(config.universe.tickers)} assets</li>
        <li><strong>Rebalancing:</strong> {config.rebalancing.cadence.value if hasattr(config.rebalancing.cadence, 'value') else config.rebalancing.cadence}</li>
        <li><strong>Model:</strong> {config.model.type.value if hasattr(config.model.type, 'value') else config.model.type}</li>
        <li><strong>Optimizer:</strong> {config.optimizer.type.value if hasattr(config.optimizer.type, 'value') else config.optimizer.type}</li>
    </ul>
</body>
</html>
"""
    return html
