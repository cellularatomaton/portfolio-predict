"""
Reporting module for Portfolio Predict.

Provides report generation with Jinja2 templates and Plotly charts.
"""

from engine.reporting.generator import ReportGenerator, ReportData
from engine.reporting.plots import (
    plot_cumulative_returns,
    plot_drawdown,
    plot_weights_over_time,
    plot_sector_allocation,
    plot_risk_contribution,
)

__all__ = [
    "ReportGenerator",
    "ReportData",
    "plot_cumulative_returns",
    "plot_drawdown",
    "plot_weights_over_time",
    "plot_sector_allocation",
    "plot_risk_contribution",
]
