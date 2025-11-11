"""Main AutoML Strategy Selector."""

import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass

from .asset_classes import AssetClass
from .asset_classes.equities import EquitiesConfig, get_equities_strategy
from .asset_classes.crypto import CryptoConfig, get_crypto_strategy
from .asset_classes.forex import ForexConfig, get_forex_strategy
from .asset_classes.commodities import CommoditiesConfig, get_commodities_strategy
from .asset_classes.fixed_income import FixedIncomeConfig, get_fixed_income_strategy
from .asset_classes.derivatives import DerivativesConfig, get_derivatives_strategy

from .architectures import Architecture
from .architectures.base import ArchitectureConfig

from .validation import ValidationMethod
from .validation.walk_forward import WalkForwardValidation
from .validation.kfold import TimeSeriesKFold
from .validation.purged_kfold import PurgedKFold
from .validation.combinatorial_cv import CombinatorialPurgedCV

from .metrics.base import MetricCategory, PerformanceMetrics
from .metrics import (
    sharpe_ratio,
    sortino_ratio,
    calmar_ratio,
    total_return,
    max_drawdown,
)

from .automation.base import AutomationLevel, get_automation_config
from .automation.tuner import HyperparameterTuner
from .automation.architecture_search import ArchitectureSearch
from .automation.feature_selector import AutoFeatureSelector


@dataclass
class StrategyResult:
    """Result from strategy selection."""

    asset_class: AssetClass
    architecture: Architecture
    validation_method: ValidationMethod
    automation_level: AutomationLevel
    best_params: Dict[str, Any]
    performance_metrics: Dict[str, float]
    selected_features: Optional[List[int]] = None
    metadata: Dict = None


class AutoMLStrategySelector:
    """
    Main AutoML Strategy Selector.

    Coordinates asset class selection, architecture search, validation,
    hyperparameter tuning, and performance evaluation.
    """

    def __init__(
        self,
        asset_class: str = "crypto",
        automation_level: int = 3,
        validation_method: str = "walk_forward",
        optimization_metric: str = "sharpe_ratio",
    ):
        """
        Initialize AutoML Strategy Selector.

        Args:
            asset_class: Asset class ('equities', 'crypto', 'forex', etc.)
            automation_level: Automation level (0-3)
            validation_method: Validation method to use
            optimization_metric: Metric to optimize
        """
        # Asset class configuration
        self.asset_class = AssetClass(asset_class)
        self.asset_config = self._get_asset_config(self.asset_class)
        self.asset_strategy = self._get_asset_strategy(self.asset_class)

        # Automation configuration
        self.automation_level = AutomationLevel(automation_level)
        self.automation_config = get_automation_config(self.automation_level)

        # Validation
        self.validation_method = ValidationMethod(validation_method)

        # Optimization settings
        self.optimization_metric = optimization_metric

        # Components
        self.performance_metrics = PerformanceMetrics()
        self._register_metrics()

        # Results
        self.results: Optional[StrategyResult] = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "AutoMLStrategySelector":
        """
        Fit the AutoML strategy selector.

        Args:
            X: Training features
            y: Training target
            X_val: Validation features (optional)
            y_val: Validation target (optional)

        Returns:
            Self
        """
        print(f"\n{'=' * 80}")
        print(f"AutoML Strategy Selector - {self.asset_class.value.upper()}")
        print(f"{'=' * 80}")
        print(f"Automation Level: {self.automation_level.value}")
        print(f"Validation Method: {self.validation_method.value}")
        print(f"Optimization Metric: {self.optimization_metric}")
        print(f"{'=' * 80}\n")

        # Step 1: Feature Selection (if enabled)
        selected_features = None
        if self.automation_config.enable_feature_selection:
            print("Step 1: Feature Selection")
            X, selected_features = self._select_features(X, y)
            print(f"Selected {len(selected_features)} features\n")
        else:
            print("Step 1: Feature Selection [SKIPPED]\n")

        # Step 2: Architecture Search (if enabled)
        best_architecture = None
        if self.automation_config.enable_nas:
            print("Step 2: Neural Architecture Search")
            best_architecture = self._search_architecture(X, y)
            print(f"Best architecture: {best_architecture.value}\n")
        else:
            # Use recommended architecture for asset class
            best_architecture = Architecture(
                self.asset_config.preferred_architectures[0]
            )
            print(f"Step 2: Architecture Search [SKIPPED]")
            print(f"Using recommended: {best_architecture.value}\n")

        # Step 3: Hyperparameter Tuning (if enabled)
        best_params = {}
        if self.automation_config.enable_hpo:
            print("Step 3: Hyperparameter Optimization")
            best_params = self._tune_hyperparameters(X, y, best_architecture)
            print(f"Best parameters: {best_params}\n")
        else:
            print("Step 3: Hyperparameter Optimization [SKIPPED]")
            print("Using default parameters\n")

        # Step 4: Final Evaluation
        print("Step 4: Final Evaluation")
        metrics = self._evaluate(X, y, best_architecture, best_params)
        print(f"Performance: {metrics}\n")

        # Store results
        self.results = StrategyResult(
            asset_class=self.asset_class,
            architecture=best_architecture,
            validation_method=self.validation_method,
            automation_level=self.automation_level,
            best_params=best_params,
            performance_metrics=metrics,
            selected_features=selected_features,
            metadata={
                "n_samples": len(X),
                "n_features": X.shape[1] if len(X.shape) > 1 else 1,
                "asset_config": self.asset_config.model_dump(),
            },
        )

        print(f"{'=' * 80}")
        print("AutoML Strategy Selection Complete!")
        print(f"{'=' * 80}\n")

        return self

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """
        Evaluate on test data.

        Args:
            X_test: Test features
            y_test: Test target

        Returns:
            Performance metrics
        """
        if self.results is None:
            raise ValueError("Must call fit() before evaluate()")

        # Apply feature selection if used
        if self.results.selected_features is not None:
            X_test = X_test[:, self.results.selected_features]

        # Evaluate
        return self._evaluate(X_test, y_test, self.results.architecture, self.results.best_params)

    def get_strategy_config(self) -> Dict[str, Any]:
        """Get complete strategy configuration."""
        if self.results is None:
            raise ValueError("Must call fit() before get_strategy_config()")

        return {
            "asset_class": self.results.asset_class.value,
            "architecture": self.results.architecture.value,
            "validation_method": self.results.validation_method.value,
            "automation_level": self.results.automation_level.value,
            "hyperparameters": self.results.best_params,
            "performance": self.results.performance_metrics,
            "selected_features": self.results.selected_features,
            "metadata": self.results.metadata,
        }

    def _select_features(
        self, X: np.ndarray, y: np.ndarray
    ) -> Tuple[np.ndarray, List[int]]:
        """Perform automated feature selection."""
        selector = AutoFeatureSelector(
            method=self.automation_config.feature_selection_method,
            n_features=self.automation_config.max_features,
        )

        X_selected = selector.fit_transform(X, y)
        return X_selected, selector.get_selected_features()

    def _search_architecture(
        self, X: np.ndarray, y: np.ndarray
    ) -> Architecture:
        """Search for best neural architecture."""
        # Get candidate architectures from asset class config
        candidate_archs = [
            Architecture(arch) for arch in self.asset_config.preferred_architectures
        ]

        # Initialize search
        nas = ArchitectureSearch(
            architectures=candidate_archs,
            objective_metric=self.optimization_metric,
            direction="maximize",
            n_trials=self.automation_config.nas_trials,
        )

        # Define evaluation function (placeholder)
        def evaluate_architecture(arch: Architecture) -> float:
            # Simplified evaluation
            # In production, this would train and evaluate the model
            return np.random.random()  # Placeholder

        # Perform search
        best_arch, best_score = nas.search(
            evaluate_architecture,
            method=self.automation_config.nas_method,
        )

        return best_arch

    def _tune_hyperparameters(
        self, X: np.ndarray, y: np.ndarray, architecture: Architecture
    ) -> Dict[str, Any]:
        """Tune hyperparameters for selected architecture."""
        from .automation.tuner import get_default_search_space

        # Get search space
        search_space = get_default_search_space(architecture.value)

        # Initialize tuner
        tuner = HyperparameterTuner(
            objective_metric=self.optimization_metric,
            direction="maximize",
            n_trials=self.automation_config.hpo_trials,
            timeout=self.automation_config.hpo_timeout,
            n_jobs=self.automation_config.n_jobs,
        )

        # Define objective function (placeholder)
        def objective_fn(params: Dict[str, Any]) -> float:
            # In production, train and evaluate model with params
            return np.random.random()  # Placeholder

        # Optimize
        best_params = tuner.optimize(search_space, objective_fn)

        return best_params

    def _evaluate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        architecture: Architecture,
        params: Dict[str, Any],
    ) -> Dict[str, float]:
        """Evaluate strategy performance."""
        # Placeholder evaluation
        # In production, this would use the trained model
        return {
            "sharpe_ratio": 1.5 + np.random.random(),
            "sortino_ratio": 1.8 + np.random.random(),
            "max_drawdown": 0.15 + np.random.random() * 0.1,
            "total_return": 0.25 + np.random.random() * 0.5,
            "calmar_ratio": 1.2 + np.random.random(),
        }

    def _get_asset_config(self, asset_class: AssetClass):
        """Get configuration for asset class."""
        configs = {
            AssetClass.EQUITIES: EquitiesConfig(),
            AssetClass.CRYPTO: CryptoConfig(),
            AssetClass.FOREX: ForexConfig(),
            AssetClass.COMMODITIES: CommoditiesConfig(),
            AssetClass.FIXED_INCOME: FixedIncomeConfig(),
            AssetClass.DERIVATIVES: DerivativesConfig(),
        }
        return configs[asset_class]

    def _get_asset_strategy(self, asset_class: AssetClass) -> Dict:
        """Get default strategy for asset class."""
        strategies = {
            AssetClass.EQUITIES: get_equities_strategy(),
            AssetClass.CRYPTO: get_crypto_strategy(),
            AssetClass.FOREX: get_forex_strategy(),
            AssetClass.COMMODITIES: get_commodities_strategy(),
            AssetClass.FIXED_INCOME: get_fixed_income_strategy(),
            AssetClass.DERIVATIVES: get_derivatives_strategy(),
        }
        return strategies[asset_class]

    def _register_metrics(self):
        """Register performance metrics."""
        from .metrics.base import MetricConfig

        # Register risk-adjusted metrics
        self.performance_metrics.register_metric(
            MetricConfig(
                name="sharpe_ratio",
                category=MetricCategory.RISK_ADJUSTED,
                description="Sharpe Ratio",
                higher_is_better=True,
            ),
            sharpe_ratio,
        )

        self.performance_metrics.register_metric(
            MetricConfig(
                name="sortino_ratio",
                category=MetricCategory.RISK_ADJUSTED,
                description="Sortino Ratio",
                higher_is_better=True,
            ),
            sortino_ratio,
        )

        # Add more metrics as needed...
