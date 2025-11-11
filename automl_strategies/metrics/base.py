"""Base classes for performance metrics."""

from enum import Enum
from typing import Dict, List, Callable, Any
from pydantic import BaseModel, Field
import numpy as np


class MetricCategory(str, Enum):
    """Categories of performance metrics."""

    RISK_ADJUSTED = "risk_adjusted"
    RETURNS = "returns"
    RISK = "risk"
    CLASSIFICATION = "classification"
    REGRESSION = "regression"


class MetricConfig(BaseModel):
    """Configuration for a performance metric."""

    name: str
    category: MetricCategory
    description: str
    higher_is_better: bool = True
    requires_benchmark: bool = False
    requires_risk_free_rate: bool = False
    requires_predictions: bool = True
    metadata: Dict = Field(default_factory=dict)

    class Config:
        use_enum_values = True


class PerformanceMetrics:
    """
    Performance metrics calculator for trading strategies.

    Calculates and manages various performance metrics including:
    - Risk-adjusted returns (Sharpe, Sortino, Calmar)
    - Return metrics (Total return, CAGR, Alpha, Beta)
    - Risk metrics (Max drawdown, VaR, CVaR)
    - Classification metrics (Accuracy, Precision, Recall, F1)
    """

    def __init__(self):
        self.metrics: Dict[str, Callable] = {}
        self.metric_configs: Dict[str, MetricConfig] = {}

    def register_metric(self, config: MetricConfig, func: Callable):
        """Register a new metric."""
        self.metrics[config.name] = func
        self.metric_configs[config.name] = config

    def calculate(
        self,
        metric_name: str,
        returns: np.ndarray = None,
        predictions: np.ndarray = None,
        actuals: np.ndarray = None,
        **kwargs,
    ) -> float:
        """Calculate a specific metric."""
        if metric_name not in self.metrics:
            raise ValueError(f"Metric '{metric_name}' not registered")

        config = self.metric_configs[metric_name]
        func = self.metrics[metric_name]

        # Validate inputs
        if config.requires_predictions and predictions is None:
            raise ValueError(f"Metric '{metric_name}' requires predictions")

        # Call metric function
        return func(
            returns=returns,
            predictions=predictions,
            actuals=actuals,
            **kwargs,
        )

    def calculate_all(
        self,
        returns: np.ndarray = None,
        predictions: np.ndarray = None,
        actuals: np.ndarray = None,
        categories: List[MetricCategory] = None,
        **kwargs,
    ) -> Dict[str, float]:
        """Calculate all metrics or metrics in specified categories."""
        results = {}

        for name, config in self.metric_configs.items():
            # Filter by category if specified
            if categories and config.category not in categories:
                continue

            try:
                value = self.calculate(
                    name,
                    returns=returns,
                    predictions=predictions,
                    actuals=actuals,
                    **kwargs,
                )
                results[name] = value
            except Exception as e:
                results[name] = np.nan

        return results

    def get_metrics_by_category(
        self, category: MetricCategory
    ) -> List[str]:
        """Get all metric names in a category."""
        return [
            name
            for name, config in self.metric_configs.items()
            if config.category == category
        ]

    def get_optimization_metric(
        self, category: MetricCategory = MetricCategory.RISK_ADJUSTED
    ) -> str:
        """Get the primary optimization metric for a category."""
        metrics = self.get_metrics_by_category(category)
        if not metrics:
            raise ValueError(f"No metrics found for category {category}")
        return metrics[0]  # Default to first metric
