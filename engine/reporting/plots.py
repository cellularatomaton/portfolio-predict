"""
Plotly chart generation for Portfolio Predict.

Provides interactive charts for portfolio performance visualization.
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def plot_cumulative_returns(
    returns: pd.Series,
    benchmark: Optional[pd.Series] = None,
    title: str = "Cumulative Returns",
) -> go.Figure:
    """Plot cumulative returns over time.

    Args:
        returns: Portfolio returns series
        benchmark: Optional benchmark returns
        title: Chart title

    Returns:
        Plotly Figure
    """
    # Compute cumulative returns
    cum_returns = (1 + returns).cumprod() - 1

    fig = go.Figure()

    # Portfolio
    fig.add_trace(go.Scatter(
        x=cum_returns.index,
        y=cum_returns.values,
        mode="lines",
        name="Portfolio",
        line=dict(color="#2196F3", width=2),
    ))

    # Benchmark
    if benchmark is not None:
        cum_benchmark = (1 + benchmark).cumprod() - 1
        fig.add_trace(go.Scatter(
            x=cum_benchmark.index,
            y=cum_benchmark.values,
            mode="lines",
            name="Benchmark",
            line=dict(color="#9E9E9E", width=1, dash="dash"),
        ))

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Cumulative Return",
        yaxis_tickformat=".1%",
        hovermode="x unified",
        template="plotly_white",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    )

    return fig


def plot_drawdown(
    returns: pd.Series,
    title: str = "Drawdown",
) -> go.Figure:
    """Plot drawdown over time.

    Args:
        returns: Portfolio returns series
        title: Chart title

    Returns:
        Plotly Figure
    """
    # Compute drawdown
    cum_returns = (1 + returns).cumprod()
    rolling_max = cum_returns.cummax()
    drawdown = (cum_returns - rolling_max) / rolling_max

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=drawdown.index,
        y=drawdown.values,
        mode="lines",
        name="Drawdown",
        fill="tozeroy",
        line=dict(color="#F44336", width=1),
        fillcolor="rgba(244, 67, 54, 0.3)",
    ))

    # Add max drawdown annotation
    min_dd_idx = drawdown.idxmin()
    min_dd = drawdown.min()

    fig.add_annotation(
        x=min_dd_idx,
        y=min_dd,
        text=f"Max DD: {min_dd:.1%}",
        showarrow=True,
        arrowhead=2,
    )

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Drawdown",
        yaxis_tickformat=".1%",
        hovermode="x unified",
        template="plotly_white",
    )

    return fig


def plot_weights_over_time(
    weights_history: pd.DataFrame,
    title: str = "Portfolio Weights Over Time",
    top_n: int = 10,
) -> go.Figure:
    """Plot portfolio weights as stacked area chart.

    Args:
        weights_history: DataFrame with date, ticker, weight columns
        title: Chart title
        top_n: Number of top positions to show individually

    Returns:
        Plotly Figure
    """
    # Pivot to wide format
    pivot = weights_history.pivot(index="date", columns="ticker", values="weight")
    pivot = pivot.fillna(0)

    # Get top N tickers by average weight
    avg_weights = pivot.mean().sort_values(ascending=False)
    top_tickers = avg_weights.head(top_n).index.tolist()

    # Combine others
    other_tickers = [t for t in pivot.columns if t not in top_tickers]
    if other_tickers:
        pivot["Other"] = pivot[other_tickers].sum(axis=1)
        pivot = pivot.drop(columns=other_tickers)
        top_tickers.append("Other")

    fig = go.Figure()

    # Add traces in reverse order for proper stacking
    colors = [
        "#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#F44336",
        "#00BCD4", "#FFEB3B", "#795548", "#607D8B", "#E91E63", "#9E9E9E"
    ]

    for i, ticker in enumerate(reversed(top_tickers)):
        fig.add_trace(go.Scatter(
            x=pivot.index,
            y=pivot[ticker].values,
            mode="lines",
            name=ticker,
            stackgroup="one",
            line=dict(width=0.5, color=colors[i % len(colors)]),
        ))

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Weight",
        yaxis_tickformat=".0%",
        hovermode="x unified",
        template="plotly_white",
        legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99),
    )

    return fig


def plot_sector_allocation(
    sector_weights: Dict[str, float],
    title: str = "Sector Allocation",
) -> go.Figure:
    """Plot sector allocation as pie chart.

    Args:
        sector_weights: Dictionary mapping sector to weight
        title: Chart title

    Returns:
        Plotly Figure
    """
    # Filter small allocations
    filtered = {k: v for k, v in sector_weights.items() if v >= 0.01}

    # Sort by weight
    sorted_items = sorted(filtered.items(), key=lambda x: -x[1])
    sectors = [item[0] for item in sorted_items]
    weights = [item[1] for item in sorted_items]

    colors = [
        "#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#F44336",
        "#00BCD4", "#FFEB3B", "#795548", "#607D8B", "#E91E63"
    ]

    fig = go.Figure(data=[go.Pie(
        labels=sectors,
        values=weights,
        hole=0.4,
        marker=dict(colors=colors[:len(sectors)]),
        textinfo="label+percent",
        textposition="outside",
    )])

    fig.update_layout(
        title=title,
        template="plotly_white",
        showlegend=True,
        legend=dict(yanchor="middle", y=0.5),
    )

    return fig


def plot_risk_contribution(
    weights: np.ndarray,
    cov: np.ndarray,
    tickers: List[str],
    title: str = "Risk Contribution",
) -> go.Figure:
    """Plot risk contribution by asset.

    Args:
        weights: Portfolio weights
        cov: Covariance matrix
        tickers: Ticker symbols
        title: Chart title

    Returns:
        Plotly Figure
    """
    # Compute marginal risk contribution
    portfolio_vol = np.sqrt(weights @ cov @ weights)

    # Marginal contribution to risk
    mcr = cov @ weights / portfolio_vol

    # Risk contribution
    rc = weights * mcr

    # Percentage contribution
    pct_rc = rc / rc.sum()

    # Sort by contribution
    sorted_indices = np.argsort(pct_rc)[::-1]

    fig = go.Figure(data=[go.Bar(
        x=[tickers[i] for i in sorted_indices],
        y=[pct_rc[i] for i in sorted_indices],
        marker_color="#2196F3",
    )])

    fig.update_layout(
        title=title,
        xaxis_title="Asset",
        yaxis_title="Risk Contribution",
        yaxis_tickformat=".1%",
        template="plotly_white",
    )

    return fig


def plot_efficient_frontier(
    frontier_returns: List[float],
    frontier_vols: List[float],
    optimal_return: Optional[float] = None,
    optimal_vol: Optional[float] = None,
    title: str = "Efficient Frontier",
) -> go.Figure:
    """Plot efficient frontier with optimal portfolio.

    Args:
        frontier_returns: Expected returns along frontier
        frontier_vols: Volatilities along frontier
        optimal_return: Optimal portfolio return
        optimal_vol: Optimal portfolio volatility
        title: Chart title

    Returns:
        Plotly Figure
    """
    fig = go.Figure()

    # Frontier curve
    fig.add_trace(go.Scatter(
        x=frontier_vols,
        y=frontier_returns,
        mode="lines",
        name="Efficient Frontier",
        line=dict(color="#2196F3", width=2),
    ))

    # Optimal portfolio
    if optimal_return is not None and optimal_vol is not None:
        fig.add_trace(go.Scatter(
            x=[optimal_vol],
            y=[optimal_return],
            mode="markers",
            name="Optimal Portfolio",
            marker=dict(color="#F44336", size=12, symbol="star"),
        ))

    fig.update_layout(
        title=title,
        xaxis_title="Volatility",
        yaxis_title="Expected Return",
        xaxis_tickformat=".1%",
        yaxis_tickformat=".1%",
        template="plotly_white",
    )

    return fig


def plot_returns_distribution(
    returns: pd.Series,
    title: str = "Returns Distribution",
) -> go.Figure:
    """Plot histogram of returns.

    Args:
        returns: Returns series
        title: Chart title

    Returns:
        Plotly Figure
    """
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Distribution", "Q-Q Plot"])

    # Histogram
    fig.add_trace(go.Histogram(
        x=returns.values,
        nbinsx=50,
        name="Returns",
        marker_color="#2196F3",
    ), row=1, col=1)

    # Q-Q plot
    from scipy import stats
    sorted_returns = np.sort(returns.dropna().values)
    theoretical_quantiles = stats.norm.ppf(np.linspace(0.01, 0.99, len(sorted_returns)))

    fig.add_trace(go.Scatter(
        x=theoretical_quantiles,
        y=sorted_returns,
        mode="markers",
        name="Q-Q",
        marker=dict(color="#2196F3", size=4),
    ), row=1, col=2)

    # Add diagonal line
    fig.add_trace(go.Scatter(
        x=[theoretical_quantiles.min(), theoretical_quantiles.max()],
        y=[theoretical_quantiles.min() * returns.std() + returns.mean(),
           theoretical_quantiles.max() * returns.std() + returns.mean()],
        mode="lines",
        name="Normal",
        line=dict(color="#F44336", dash="dash"),
    ), row=1, col=2)

    fig.update_layout(
        title=title,
        template="plotly_white",
        showlegend=False,
    )

    return fig
