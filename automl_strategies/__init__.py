"""
AutoML Trading Strategies Framework

A comprehensive framework for automated machine learning strategies
organized by asset class, neural architecture, validation approach,
performance metrics, and automation degree.
"""

from .strategy_selector import AutoMLStrategySelector
from .asset_classes import AssetClass
from .architectures import Architecture
from .validation import ValidationMethod
from .metrics import PerformanceMetrics
from .automation import AutomationLevel

__version__ = "0.1.0"
__all__ = [
    "AutoMLStrategySelector",
    "AssetClass",
    "Architecture",
    "ValidationMethod",
    "PerformanceMetrics",
    "AutomationLevel",
]
