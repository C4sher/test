"""Performance metrics for trading strategies."""

from .base import MetricCategory, PerformanceMetrics
from .risk_adjusted import (
    sharpe_ratio,
    sortino_ratio,
    calmar_ratio,
    information_ratio,
)
from .returns import (
    total_return,
    cagr,
    alpha,
    beta,
)
from .risk import (
    max_drawdown,
    value_at_risk,
    conditional_var,
    volatility,
)
from .classification import (
    accuracy,
    precision,
    recall,
    f1_score,
    roc_auc,
)

__all__ = [
    "MetricCategory",
    "PerformanceMetrics",
    "sharpe_ratio",
    "sortino_ratio",
    "calmar_ratio",
    "information_ratio",
    "total_return",
    "cagr",
    "alpha",
    "beta",
    "max_drawdown",
    "value_at_risk",
    "conditional_var",
    "volatility",
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc",
]
