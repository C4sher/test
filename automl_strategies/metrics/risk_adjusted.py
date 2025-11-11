"""Risk-adjusted return metrics."""

import numpy as np
from typing import Optional


def sharpe_ratio(
    returns: np.ndarray,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    **kwargs,
) -> float:
    """
    Calculate Sharpe Ratio.

    Sharpe Ratio = (Mean Return - Risk-Free Rate) / Std Dev of Returns

    Args:
        returns: Array of returns
        risk_free_rate: Annual risk-free rate
        periods_per_year: Number of periods per year for annualization

    Returns:
        Annualized Sharpe Ratio
    """
    if len(returns) == 0:
        return 0.0

    excess_returns = returns - (risk_free_rate / periods_per_year)

    if np.std(excess_returns) == 0:
        return 0.0

    sharpe = np.mean(excess_returns) / np.std(excess_returns)
    return sharpe * np.sqrt(periods_per_year)


def sortino_ratio(
    returns: np.ndarray,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    **kwargs,
) -> float:
    """
    Calculate Sortino Ratio.

    Like Sharpe but only penalizes downside volatility.

    Args:
        returns: Array of returns
        risk_free_rate: Annual risk-free rate
        periods_per_year: Number of periods per year

    Returns:
        Annualized Sortino Ratio
    """
    if len(returns) == 0:
        return 0.0

    excess_returns = returns - (risk_free_rate / periods_per_year)

    # Calculate downside deviation
    downside_returns = excess_returns[excess_returns < 0]

    if len(downside_returns) == 0 or np.std(downside_returns) == 0:
        return 0.0

    downside_std = np.std(downside_returns)
    sortino = np.mean(excess_returns) / downside_std

    return sortino * np.sqrt(periods_per_year)


def calmar_ratio(
    returns: np.ndarray,
    periods_per_year: int = 252,
    **kwargs,
) -> float:
    """
    Calculate Calmar Ratio.

    Calmar Ratio = CAGR / Maximum Drawdown

    Args:
        returns: Array of returns
        periods_per_year: Number of periods per year

    Returns:
        Calmar Ratio
    """
    if len(returns) == 0:
        return 0.0

    # Calculate CAGR
    cumulative_returns = np.cumprod(1 + returns)
    total_return = cumulative_returns[-1] - 1
    n_periods = len(returns)
    years = n_periods / periods_per_year

    if years == 0 or total_return <= -1:
        return 0.0

    cagr = (1 + total_return) ** (1 / years) - 1

    # Calculate max drawdown
    cumulative_max = np.maximum.accumulate(cumulative_returns)
    drawdowns = (cumulative_returns - cumulative_max) / cumulative_max
    max_dd = abs(np.min(drawdowns))

    if max_dd == 0:
        return 0.0

    return cagr / max_dd


def information_ratio(
    returns: np.ndarray,
    benchmark_returns: np.ndarray,
    periods_per_year: int = 252,
    **kwargs,
) -> float:
    """
    Calculate Information Ratio.

    Information Ratio = (Portfolio Return - Benchmark Return) / Tracking Error

    Args:
        returns: Array of portfolio returns
        benchmark_returns: Array of benchmark returns
        periods_per_year: Number of periods per year

    Returns:
        Annualized Information Ratio
    """
    if len(returns) == 0 or len(benchmark_returns) == 0:
        return 0.0

    if len(returns) != len(benchmark_returns):
        raise ValueError("Returns and benchmark must have same length")

    # Calculate active returns
    active_returns = returns - benchmark_returns

    # Calculate tracking error
    tracking_error = np.std(active_returns)

    if tracking_error == 0:
        return 0.0

    ir = np.mean(active_returns) / tracking_error
    return ir * np.sqrt(periods_per_year)


def omega_ratio(
    returns: np.ndarray,
    threshold: float = 0.0,
    **kwargs,
) -> float:
    """
    Calculate Omega Ratio.

    Ratio of probability-weighted gains to losses above/below threshold.

    Args:
        returns: Array of returns
        threshold: Return threshold

    Returns:
        Omega Ratio
    """
    if len(returns) == 0:
        return 0.0

    excess_returns = returns - threshold

    gains = excess_returns[excess_returns > 0]
    losses = abs(excess_returns[excess_returns < 0])

    if len(losses) == 0 or np.sum(losses) == 0:
        return np.inf if len(gains) > 0 else 0.0

    return np.sum(gains) / np.sum(losses)
