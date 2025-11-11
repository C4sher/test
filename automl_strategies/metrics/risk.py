"""Risk metrics for trading strategies."""

import numpy as np
from typing import Optional


def max_drawdown(returns: np.ndarray, **kwargs) -> float:
    """
    Calculate maximum drawdown.

    Max Drawdown = max((Peak - Trough) / Peak)

    Args:
        returns: Array of returns

    Returns:
        Maximum drawdown as positive decimal (e.g., 0.25 for -25% drawdown)
    """
    if len(returns) == 0:
        return 0.0

    cumulative_returns = np.cumprod(1 + returns)
    running_max = np.maximum.accumulate(cumulative_returns)
    drawdowns = (cumulative_returns - running_max) / running_max

    return abs(np.min(drawdowns))


def value_at_risk(
    returns: np.ndarray,
    confidence_level: float = 0.95,
    **kwargs,
) -> float:
    """
    Calculate Value at Risk (VaR) using historical simulation.

    VaR is the maximum loss expected at a given confidence level.

    Args:
        returns: Array of returns
        confidence_level: Confidence level (e.g., 0.95 for 95%)

    Returns:
        VaR as positive decimal
    """
    if len(returns) == 0:
        return 0.0

    return abs(np.percentile(returns, (1 - confidence_level) * 100))


def conditional_var(
    returns: np.ndarray,
    confidence_level: float = 0.95,
    **kwargs,
) -> float:
    """
    Calculate Conditional Value at Risk (CVaR), also known as Expected Shortfall.

    CVaR is the expected loss given that loss exceeds VaR.

    Args:
        returns: Array of returns
        confidence_level: Confidence level (e.g., 0.95 for 95%)

    Returns:
        CVaR as positive decimal
    """
    if len(returns) == 0:
        return 0.0

    var = value_at_risk(returns, confidence_level)

    # Calculate mean of returns below VaR threshold
    losses = returns[returns <= -var]

    if len(losses) == 0:
        return var

    return abs(np.mean(losses))


def volatility(
    returns: np.ndarray,
    periods_per_year: int = 252,
    **kwargs,
) -> float:
    """
    Calculate annualized volatility (standard deviation of returns).

    Args:
        returns: Array of returns
        periods_per_year: Number of periods per year for annualization

    Returns:
        Annualized volatility
    """
    if len(returns) == 0:
        return 0.0

    return np.std(returns) * np.sqrt(periods_per_year)


def downside_deviation(
    returns: np.ndarray,
    threshold: float = 0.0,
    periods_per_year: int = 252,
    **kwargs,
) -> float:
    """
    Calculate downside deviation (semi-deviation).

    Only considers returns below threshold.

    Args:
        returns: Array of returns
        threshold: Return threshold (default 0)
        periods_per_year: Number of periods per year

    Returns:
        Annualized downside deviation
    """
    if len(returns) == 0:
        return 0.0

    downside_returns = returns[returns < threshold]

    if len(downside_returns) == 0:
        return 0.0

    return np.std(downside_returns) * np.sqrt(periods_per_year)


def ulcer_index(returns: np.ndarray, **kwargs) -> float:
    """
    Calculate Ulcer Index (measure of downside volatility).

    Ulcer Index = sqrt(mean(drawdown^2))

    Args:
        returns: Array of returns

    Returns:
        Ulcer Index
    """
    if len(returns) == 0:
        return 0.0

    cumulative_returns = np.cumprod(1 + returns)
    running_max = np.maximum.accumulate(cumulative_returns)
    drawdowns = (cumulative_returns - running_max) / running_max

    # Square drawdowns and take mean
    squared_dd = drawdowns ** 2

    return np.sqrt(np.mean(squared_dd))


def tail_ratio(
    returns: np.ndarray,
    percentile: float = 95,
    **kwargs,
) -> float:
    """
    Calculate tail ratio (ratio of right tail to left tail).

    Tail Ratio = abs(95th percentile / 5th percentile)

    Args:
        returns: Array of returns
        percentile: Percentile for tails (default 95)

    Returns:
        Tail ratio
    """
    if len(returns) == 0:
        return 0.0

    right_tail = np.percentile(returns, percentile)
    left_tail = np.percentile(returns, 100 - percentile)

    if left_tail == 0:
        return 0.0

    return abs(right_tail / left_tail)
