"""
Performance metrics for Portfolio Predict.

Provides comprehensive metrics for evaluating prediction models
and portfolio performance including Sharpe, Sortino, drawdown, etc.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats


@dataclass
class PerformanceReport:
    """Comprehensive performance report."""

    # Return metrics
    total_return: float
    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float

    # Drawdown metrics
    max_drawdown: float
    avg_drawdown: float
    max_drawdown_duration: int  # days

    # Risk metrics
    var_95: float  # 95% Value at Risk
    cvar_95: float  # 95% Conditional VaR
    skewness: float
    kurtosis: float

    # Trading metrics
    hit_rate: float
    avg_win: float
    avg_loss: float
    win_loss_ratio: float

    # Additional info
    n_observations: int
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    benchmark_correlation: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "total_return": self.total_return,
            "annualized_return": self.annualized_return,
            "annualized_volatility": self.annualized_volatility,
            "sharpe_ratio": self.sharpe_ratio,
            "sortino_ratio": self.sortino_ratio,
            "calmar_ratio": self.calmar_ratio,
            "max_drawdown": self.max_drawdown,
            "avg_drawdown": self.avg_drawdown,
            "max_drawdown_duration": self.max_drawdown_duration,
            "var_95": self.var_95,
            "cvar_95": self.cvar_95,
            "skewness": self.skewness,
            "kurtosis": self.kurtosis,
            "hit_rate": self.hit_rate,
            "avg_win": self.avg_win,
            "avg_loss": self.avg_loss,
            "win_loss_ratio": self.win_loss_ratio,
            "n_observations": self.n_observations,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "benchmark_correlation": self.benchmark_correlation,
        }


def compute_returns_metrics(
    returns: pd.Series,
    risk_free_rate: float = 0.05,
    periods_per_year: int = 252,
) -> Dict[str, float]:
    """Compute return-based performance metrics.

    Args:
        returns: Series of returns (not cumulative)
        risk_free_rate: Annual risk-free rate
        periods_per_year: Number of periods per year

    Returns:
        Dictionary of metrics
    """
    returns = returns.dropna()
    n = len(returns)

    if n < 2:
        return {}

    # Daily risk-free rate
    rf_daily = risk_free_rate / periods_per_year

    # Total return
    cumulative = (1 + returns).cumprod()
    total_return = cumulative.iloc[-1] - 1

    # Annualized return
    years = n / periods_per_year
    annualized_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0

    # Volatility
    volatility = returns.std() * np.sqrt(periods_per_year)

    # Sharpe ratio
    excess_returns = returns - rf_daily
    sharpe = (excess_returns.mean() / returns.std() * np.sqrt(periods_per_year)
              if returns.std() > 0 else 0)

    # Sortino ratio (downside deviation)
    downside_returns = returns[returns < 0]
    downside_std = downside_returns.std() if len(downside_returns) > 0 else 0
    sortino = (excess_returns.mean() / downside_std * np.sqrt(periods_per_year)
               if downside_std > 0 else 0)

    # Drawdown
    cumulative = (1 + returns).cumprod()
    rolling_max = cumulative.cummax()
    drawdown = (cumulative - rolling_max) / rolling_max
    max_drawdown = drawdown.min()
    avg_drawdown = drawdown[drawdown < 0].mean() if (drawdown < 0).any() else 0

    # Max drawdown duration
    is_drawdown = drawdown < 0
    drawdown_groups = (~is_drawdown).cumsum()
    drawdown_lengths = is_drawdown.groupby(drawdown_groups).sum()
    max_drawdown_duration = int(drawdown_lengths.max()) if len(drawdown_lengths) > 0 else 0

    # Calmar ratio
    calmar = annualized_return / abs(max_drawdown) if max_drawdown != 0 else 0

    # VaR and CVaR
    var_95 = np.percentile(returns, 5)
    cvar_95 = returns[returns <= var_95].mean() if (returns <= var_95).any() else var_95

    # Higher moments
    skewness = scipy_stats.skew(returns)
    kurtosis = scipy_stats.kurtosis(returns)

    # Win/loss
    wins = returns[returns > 0]
    losses = returns[returns < 0]
    hit_rate = len(wins) / n if n > 0 else 0
    avg_win = wins.mean() if len(wins) > 0 else 0
    avg_loss = losses.mean() if len(losses) > 0 else 0
    win_loss_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else float("inf")

    return {
        "total_return": float(total_return),
        "annualized_return": float(annualized_return),
        "annualized_volatility": float(volatility),
        "sharpe_ratio": float(sharpe),
        "sortino_ratio": float(sortino),
        "calmar_ratio": float(calmar),
        "max_drawdown": float(max_drawdown),
        "avg_drawdown": float(avg_drawdown),
        "max_drawdown_duration": max_drawdown_duration,
        "var_95": float(var_95),
        "cvar_95": float(cvar_95),
        "skewness": float(skewness),
        "kurtosis": float(kurtosis),
        "hit_rate": float(hit_rate),
        "avg_win": float(avg_win),
        "avg_loss": float(avg_loss),
        "win_loss_ratio": float(win_loss_ratio),
        "n_observations": n,
    }


def compute_model_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """Compute model prediction metrics.

    Args:
        y_true: True values
        y_pred: Predicted values

    Returns:
        Dictionary of metrics
    """
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    # Filter valid values
    valid = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[valid]
    y_pred = y_pred[valid]

    if len(y_true) < 2:
        return {}

    # Regression metrics
    r2 = r2_score(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)

    # Information coefficient (rank correlation)
    ic, ic_pvalue = scipy_stats.spearmanr(y_true, y_pred)

    # Pearson correlation
    pearson, pearson_pvalue = scipy_stats.pearsonr(y_true, y_pred)

    # Hit rate (direction accuracy)
    hit_rate = np.mean(np.sign(y_true) == np.sign(y_pred))

    # Top/bottom quintile accuracy
    n = len(y_true)
    quintile_size = n // 5

    if quintile_size > 0:
        true_ranks = scipy_stats.rankdata(y_true)
        pred_ranks = scipy_stats.rankdata(y_pred)

        # Top quintile precision
        true_top = true_ranks > (n - quintile_size)
        pred_top = pred_ranks > (n - quintile_size)
        top_precision = np.sum(true_top & pred_top) / np.sum(pred_top) if np.sum(pred_top) > 0 else 0

        # Bottom quintile precision
        true_bottom = true_ranks <= quintile_size
        pred_bottom = pred_ranks <= quintile_size
        bottom_precision = np.sum(true_bottom & pred_bottom) / np.sum(pred_bottom) if np.sum(pred_bottom) > 0 else 0
    else:
        top_precision = 0
        bottom_precision = 0

    return {
        "r2_score": float(r2),
        "mse": float(mse),
        "rmse": float(rmse),
        "mae": float(mae),
        "information_coefficient": float(ic) if not np.isnan(ic) else 0.0,
        "ic_pvalue": float(ic_pvalue) if not np.isnan(ic_pvalue) else 1.0,
        "pearson_correlation": float(pearson) if not np.isnan(pearson) else 0.0,
        "pearson_pvalue": float(pearson_pvalue) if not np.isnan(pearson_pvalue) else 1.0,
        "hit_rate": float(hit_rate),
        "top_quintile_precision": float(top_precision),
        "bottom_quintile_precision": float(bottom_precision),
        "n_observations": len(y_true),
    }


def compute_portfolio_metrics(
    weights_history: pd.DataFrame,
    returns: pd.DataFrame,
    benchmark_returns: Optional[pd.Series] = None,
) -> Dict[str, float]:
    """Compute portfolio-level metrics.

    Args:
        weights_history: DataFrame with date, ticker, weight columns
        returns: DataFrame with date, ticker, return columns
        benchmark_returns: Optional benchmark return series

    Returns:
        Dictionary of metrics
    """
    # Compute portfolio returns
    merged = weights_history.merge(
        returns,
        on=["date", "ticker"],
        how="inner",
    )

    if merged.empty:
        return {}

    # Daily portfolio returns
    daily_returns = (
        merged.groupby("date")
        .apply(lambda x: (x["weight"] * x["return"]).sum())
        .sort_index()
    )

    # Get return metrics
    return_metrics = compute_returns_metrics(daily_returns)

    # Turnover
    turnover_by_date = []
    dates = sorted(weights_history["date"].unique())

    for i in range(1, len(dates)):
        prev_date = dates[i - 1]
        curr_date = dates[i]

        prev_weights = weights_history[weights_history["date"] == prev_date].set_index("ticker")["weight"]
        curr_weights = weights_history[weights_history["date"] == curr_date].set_index("ticker")["weight"]

        # Align
        all_tickers = set(prev_weights.index) | set(curr_weights.index)
        prev_aligned = prev_weights.reindex(all_tickers, fill_value=0)
        curr_aligned = curr_weights.reindex(all_tickers, fill_value=0)

        turnover = np.abs(curr_aligned - prev_aligned).sum() / 2
        turnover_by_date.append(turnover)

    avg_turnover = np.mean(turnover_by_date) if turnover_by_date else 0

    # Concentration (HHI)
    hhi_by_date = []
    for date_val in dates:
        date_weights = weights_history[weights_history["date"] == date_val]["weight"]
        hhi = (date_weights ** 2).sum()
        hhi_by_date.append(hhi)

    avg_concentration = np.mean(hhi_by_date) if hhi_by_date else 0

    # Effective number of holdings
    effective_n = 1 / avg_concentration if avg_concentration > 0 else 0

    # Benchmark comparison
    if benchmark_returns is not None:
        # Align dates
        common_dates = daily_returns.index.intersection(benchmark_returns.index)
        if len(common_dates) > 0:
            port_aligned = daily_returns.loc[common_dates]
            bench_aligned = benchmark_returns.loc[common_dates]

            # Correlation
            correlation = port_aligned.corr(bench_aligned)

            # Tracking error
            active_returns = port_aligned - bench_aligned
            tracking_error = active_returns.std() * np.sqrt(252)

            # Information ratio
            info_ratio = active_returns.mean() / active_returns.std() * np.sqrt(252) if active_returns.std() > 0 else 0

            # Beta
            covariance = np.cov(port_aligned, bench_aligned)[0, 1]
            benchmark_var = bench_aligned.var()
            beta = covariance / benchmark_var if benchmark_var > 0 else 1

            # Alpha (Jensen's alpha, annualized)
            alpha = (port_aligned.mean() - beta * bench_aligned.mean()) * 252
        else:
            correlation = 0
            tracking_error = 0
            info_ratio = 0
            beta = 1
            alpha = 0
    else:
        correlation = None
        tracking_error = None
        info_ratio = None
        beta = None
        alpha = None

    result = {
        **return_metrics,
        "avg_turnover": float(avg_turnover),
        "avg_concentration_hhi": float(avg_concentration),
        "effective_n_holdings": float(effective_n),
        "n_rebalances": len(dates) - 1,
    }

    if correlation is not None:
        result.update({
            "benchmark_correlation": float(correlation),
            "tracking_error": float(tracking_error),
            "information_ratio": float(info_ratio),
            "beta": float(beta),
            "alpha": float(alpha),
        })

    return result


def compute_performance_report(
    returns: pd.Series,
    risk_free_rate: float = 0.05,
    benchmark_returns: Optional[pd.Series] = None,
) -> PerformanceReport:
    """Compute comprehensive performance report.

    Args:
        returns: Series of returns
        risk_free_rate: Annual risk-free rate
        benchmark_returns: Optional benchmark returns

    Returns:
        PerformanceReport object
    """
    metrics = compute_returns_metrics(returns, risk_free_rate)

    benchmark_corr = None
    if benchmark_returns is not None:
        common_idx = returns.index.intersection(benchmark_returns.index)
        if len(common_idx) > 0:
            benchmark_corr = returns.loc[common_idx].corr(benchmark_returns.loc[common_idx])

    return PerformanceReport(
        total_return=metrics.get("total_return", 0),
        annualized_return=metrics.get("annualized_return", 0),
        annualized_volatility=metrics.get("annualized_volatility", 0),
        sharpe_ratio=metrics.get("sharpe_ratio", 0),
        sortino_ratio=metrics.get("sortino_ratio", 0),
        calmar_ratio=metrics.get("calmar_ratio", 0),
        max_drawdown=metrics.get("max_drawdown", 0),
        avg_drawdown=metrics.get("avg_drawdown", 0),
        max_drawdown_duration=metrics.get("max_drawdown_duration", 0),
        var_95=metrics.get("var_95", 0),
        cvar_95=metrics.get("cvar_95", 0),
        skewness=metrics.get("skewness", 0),
        kurtosis=metrics.get("kurtosis", 0),
        hit_rate=metrics.get("hit_rate", 0),
        avg_win=metrics.get("avg_win", 0),
        avg_loss=metrics.get("avg_loss", 0),
        win_loss_ratio=metrics.get("win_loss_ratio", 0),
        n_observations=metrics.get("n_observations", 0),
        start_date=str(returns.index.min()) if len(returns) > 0 else None,
        end_date=str(returns.index.max()) if len(returns) > 0 else None,
        benchmark_correlation=benchmark_corr,
    )
