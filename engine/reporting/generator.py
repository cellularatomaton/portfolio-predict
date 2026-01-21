"""
Report generation for Portfolio Predict.

Generates markdown and HTML reports using Jinja2 templates.
"""

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from jinja2 import Environment, FileSystemLoader, PackageLoader


@dataclass
class ReportData:
    """Data container for report generation."""

    run_id: str
    run_date: date
    status: str

    # Portfolio metrics
    metrics: Dict[str, float] = field(default_factory=dict)

    # Weights
    weights: pd.DataFrame = field(default_factory=pd.DataFrame)
    sector_weights: Dict[str, float] = field(default_factory=dict)

    # Time series
    returns_history: Optional[pd.Series] = None
    weights_history: Optional[pd.DataFrame] = None
    benchmark_returns: Optional[pd.Series] = None

    # Configuration
    config_summary: Dict[str, Any] = field(default_factory=dict)

    # Attribution
    polymarket_signals: List[Dict[str, Any]] = field(default_factory=list)

    # Charts (base64 encoded or Plotly JSON)
    charts: Dict[str, str] = field(default_factory=dict)


class ReportGenerator:
    """Generates portfolio reports from templates."""

    def __init__(
        self,
        template_dir: Optional[Path] = None,
    ):
        """Initialize report generator.

        Args:
            template_dir: Directory containing templates (uses built-in if None)
        """
        if template_dir and template_dir.exists():
            self.env = Environment(
                loader=FileSystemLoader(str(template_dir)),
                autoescape=True,
            )
        else:
            # Use built-in templates
            self.env = Environment(
                loader=PackageLoader("engine.reporting", "templates"),
                autoescape=True,
            )

        # Add custom filters
        self.env.filters["format_pct"] = lambda x: f"{x:.2%}" if x is not None else "N/A"
        self.env.filters["format_num"] = lambda x: f"{x:.2f}" if x is not None else "N/A"

    def generate_markdown(
        self,
        data: ReportData,
        template_name: str = "report.md.j2",
    ) -> str:
        """Generate markdown report.

        Args:
            data: Report data
            template_name: Template filename

        Returns:
            Markdown string
        """
        try:
            template = self.env.get_template(template_name)
        except Exception:
            # Fallback to inline template
            return self._generate_inline_markdown(data)

        return template.render(data=data, report_date=date.today())

    def generate_html(
        self,
        data: ReportData,
        template_name: str = "report.html.j2",
        include_charts: bool = True,
    ) -> str:
        """Generate HTML report.

        Args:
            data: Report data
            template_name: Template filename
            include_charts: Include interactive charts

        Returns:
            HTML string
        """
        # Generate charts if needed
        if include_charts and not data.charts:
            data.charts = self._generate_charts(data)

        try:
            template = self.env.get_template(template_name)
        except Exception:
            # Fallback to inline template
            return self._generate_inline_html(data)

        return template.render(data=data, report_date=date.today())

    def save_report(
        self,
        data: ReportData,
        output_path: Path,
        format: str = "both",
    ) -> List[Path]:
        """Save report to file(s).

        Args:
            data: Report data
            output_path: Base output path (without extension)
            format: 'markdown', 'html', or 'both'

        Returns:
            List of saved file paths
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        saved = []

        if format in ["markdown", "both"]:
            md_content = self.generate_markdown(data)
            md_path = output_path.with_suffix(".md")
            md_path.write_text(md_content)
            saved.append(md_path)

        if format in ["html", "both"]:
            html_content = self.generate_html(data)
            html_path = output_path.with_suffix(".html")
            html_path.write_text(html_content)
            saved.append(html_path)

        return saved

    def _generate_charts(self, data: ReportData) -> Dict[str, str]:
        """Generate charts for report.

        Args:
            data: Report data

        Returns:
            Dictionary of chart HTML/JSON
        """
        from engine.reporting.plots import (
            plot_cumulative_returns,
            plot_drawdown,
            plot_sector_allocation,
            plot_weights_over_time,
        )

        charts = {}

        # Cumulative returns
        if data.returns_history is not None:
            fig = plot_cumulative_returns(
                data.returns_history,
                benchmark=data.benchmark_returns,
            )
            charts["cumulative_returns"] = fig.to_html(include_plotlyjs="cdn", full_html=False)

            # Drawdown
            fig = plot_drawdown(data.returns_history)
            charts["drawdown"] = fig.to_html(include_plotlyjs=False, full_html=False)

        # Sector allocation
        if data.sector_weights:
            fig = plot_sector_allocation(data.sector_weights)
            charts["sector_allocation"] = fig.to_html(include_plotlyjs=False, full_html=False)

        # Weights over time
        if data.weights_history is not None and not data.weights_history.empty:
            fig = plot_weights_over_time(data.weights_history)
            charts["weights_history"] = fig.to_html(include_plotlyjs=False, full_html=False)

        return charts

    def _generate_inline_markdown(self, data: ReportData) -> str:
        """Generate markdown without template."""
        lines = [
            f"# Portfolio Report - {data.run_id}",
            "",
            f"**Date:** {data.run_date}",
            f"**Status:** {data.status}",
            "",
            "## Performance Metrics",
            "",
            "| Metric | Value |",
            "|--------|-------|",
        ]

        for name, value in data.metrics.items():
            if "return" in name or "volatility" in name or "drawdown" in name:
                lines.append(f"| {name} | {value:.2%} |")
            else:
                lines.append(f"| {name} | {value:.2f} |")

        lines.extend([
            "",
            "## Portfolio Weights",
            "",
            "| Ticker | Weight |",
            "|--------|--------|",
        ])

        if not data.weights.empty:
            for _, row in data.weights.iterrows():
                if row.get("weight", 0) >= 0.001:
                    lines.append(f"| {row['ticker']} | {row['weight']:.1%} |")

        lines.extend([
            "",
            "## Sector Allocation",
            "",
        ])

        for sector, weight in sorted(data.sector_weights.items(), key=lambda x: -x[1]):
            if weight >= 0.001:
                lines.append(f"- **{sector}:** {weight:.1%}")

        return "\n".join(lines)

    def _generate_inline_html(self, data: ReportData) -> str:
        """Generate HTML without template."""
        # Metrics rows
        metrics_rows = ""
        for name, value in data.metrics.items():
            if "return" in name or "volatility" in name or "drawdown" in name:
                metrics_rows += f"<tr><td>{name}</td><td>{value:.2%}</td></tr>\n"
            else:
                metrics_rows += f"<tr><td>{name}</td><td>{value:.2f}</td></tr>\n"

        # Weights rows
        weights_rows = ""
        if not data.weights.empty:
            for _, row in data.weights.iterrows():
                if row.get("weight", 0) >= 0.001:
                    weights_rows += f"<tr><td>{row['ticker']}</td><td>{row['weight']:.1%}</td></tr>\n"

        # Charts
        charts_html = ""
        for name, html in data.charts.items():
            charts_html += f'<div class="chart"><h3>{name.replace("_", " ").title()}</h3>{html}</div>\n'

        return f"""<!DOCTYPE html>
<html>
<head>
    <title>Portfolio Report - {data.run_id}</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 40px; max-width: 1200px; }}
        h1 {{ color: #333; }}
        h2 {{ color: #666; border-bottom: 1px solid #ddd; padding-bottom: 10px; margin-top: 30px; }}
        table {{ border-collapse: collapse; width: 100%; max-width: 600px; margin: 20px 0; }}
        th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }}
        th {{ background-color: #f5f5f5; }}
        .chart {{ margin: 30px 0; }}
        .meta {{ color: #888; }}
    </style>
</head>
<body>
    <h1>Portfolio Report</h1>
    <p class="meta">Run ID: {data.run_id} | Date: {data.run_date}</p>

    <h2>Performance Metrics</h2>
    <table><tr><th>Metric</th><th>Value</th></tr>{metrics_rows}</table>

    <h2>Portfolio Weights</h2>
    <table><tr><th>Ticker</th><th>Weight</th></tr>{weights_rows}</table>

    {charts_html}
</body>
</html>"""
