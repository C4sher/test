"""Return-based performance metrics."""

import numpy as np
from typing import Optional


def total_return(returns: np.ndarray, **kwargs) -> float:
    """
    Calculate total cumulative return.

    Args:
        returns: Array of returns

    Returns:
        Total return as decimal (e.g., 0.25 for 25%)
    """
    if len(returns) == 0:
        return 0.0

    cumulative = np.cumprod(1 + returns)
    return cumulative[-1] - 1


def cagr(
    returns: np.ndarray,
    periods_per_year: int = 252,
    **kwargs,
) -> float:
    """
    Calculate Compound Annual Growth Rate.

    Args:
        returns: Array of returns
        periods_per_year: Number of periods per year

    Returns:
        Annualized return (CAGR)
    """
    if len(returns) == 0:
        return 0.0

    total_ret = total_return(returns)
    n_periods = len(returns)
    years = n_periods / periods_per_year

    if years == 0 or total_ret <= -1:
        return 0.0

    return (1 + total_ret) ** (1 / years) - 1


def alpha(
    returns: np.ndarray,
    benchmark_returns: np.ndarray,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    **kwargs,
) -> float:
    """
    Calculate Jensen's Alpha.

    Alpha = Portfolio Return - (Risk-Free Rate + Beta * (Benchmark Return - Risk-Free Rate))

    Args:
        returns: Array of portfolio returns
        benchmark_returns: Array of benchmark returns
        risk_free_rate: Annual risk-free rate
        periods_per_year: Number of periods per year

    Returns:
        Annualized Alpha
    """
    if len(returns) == 0 or len(benchmark_returns) == 0:
        return 0.0

    if len(returns) != len(benchmark_returns):
        raise ValueError("Returns and benchmark must have same length")

    # Calculate portfolio and benchmark excess returns
    rf_period = risk_free_rate / periods_per_year
    portfolio_excess = returns - rf_period
    benchmark_excess = benchmark_returns - rf_period

    # Calculate beta
    port_beta = beta(returns, benchmark_returns)

    # Calculate alpha
    portfolio_return = np.mean(portfolio_excess) * periods_per_year
    benchmark_return = np.mean(benchmark_excess) * periods_per_year

    return portfolio_return - (port_beta * benchmark_return)


def beta(
    returns: np.ndarray,
    benchmark_returns: np.ndarray,
    **kwargs,
) -> float:
    """
    Calculate Beta (systematic risk).

    Beta = Covariance(Returns, Benchmark) / Variance(Benchmark)

    Args:
        returns: Array of portfolio returns
        benchmark_returns: Array of benchmark returns

    Returns:
        Beta coefficient
    """
    if len(returns) == 0 or len(benchmark_returns) == 0:
        return 0.0

    if len(returns) != len(benchmark_returns):
        raise ValueError("Returns and benchmark must have same length")

    covariance = np.cov(returns, benchmark_returns)[0, 1]
    benchmark_variance = np.var(benchmark_returns)

    if benchmark_variance == 0:
        return 0.0

    return covariance / benchmark_variance


def annualized_return(
    returns: np.ndarray,
    periods_per_year: int = 252,
    **kwargs,
) -> float:
    """
    Calculate annualized return (arithmetic).

    Args:
        returns: Array of returns
        periods_per_year: Number of periods per year

    Returns:
        Annualized return
    """
    if len(returns) == 0:
        return 0.0

    return np.mean(returns) * periods_per_year


def annualized_volatility(
    returns: np.ndarray,
    periods_per_year: int = 252,
    **kwargs,
) -> float:
    """
    Calculate annualized volatility.

    Args:
        returns: Array of returns
        periods_per_year: Number of periods per year

    Returns:
        Annualized standard deviation
    """
    if len(returns) == 0:
        return 0.0

    return np.std(returns) * np.sqrt(periods_per_year)
