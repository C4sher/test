"""
Quickstart Example for AutoML Trading Strategies Framework

This example demonstrates the basic usage of the framework.
"""

import numpy as np
from automl_strategies import AutoMLStrategySelector

# Generate sample data
np.random.seed(42)
n_samples = 1000
n_features = 20

X_train = np.random.randn(n_samples, n_features)
y_train = np.random.randn(n_samples)

X_test = np.random.randn(200, n_features)
y_test = np.random.randn(200)


def main():
    print("AutoML Trading Strategies - Quickstart Example\n")

    # Example 1: Crypto trading with full AutoML
    print("=" * 80)
    print("Example 1: Cryptocurrency Trading with Full AutoML")
    print("=" * 80)

    selector = AutoMLStrategySelector(
        asset_class="crypto",
        automation_level=3,  # Full AutoML
        validation_method="walk_forward",
        optimization_metric="sharpe_ratio",
    )

    # Fit the selector
    selector.fit(X_train, y_train)

    # Evaluate on test set
    test_metrics = selector.evaluate(X_test, y_test)
    print(f"\nTest Set Performance: {test_metrics}")

    # Get strategy configuration
    config = selector.get_strategy_config()
    print(f"\nStrategy Configuration:")
    print(f"  Asset Class: {config['asset_class']}")
    print(f"  Architecture: {config['architecture']}")
    print(f"  Automation Level: {config['automation_level']}")

    # Example 2: Equity trading with manual configuration
    print("\n" + "=" * 80)
    print("Example 2: Equity Trading with Manual Configuration")
    print("=" * 80)

    selector_manual = AutoMLStrategySelector(
        asset_class="equities",
        automation_level=0,  # Manual
        validation_method="time_series_kfold",
        optimization_metric="sharpe_ratio",
    )

    selector_manual.fit(X_train, y_train)
    test_metrics_manual = selector_manual.evaluate(X_test, y_test)
    print(f"\nTest Set Performance: {test_metrics_manual}")

    # Example 3: Forex trading with automated HPO
    print("\n" + "=" * 80)
    print("Example 3: Forex Trading with Automated Hyperparameter Tuning")
    print("=" * 80)

    selector_hpo = AutoMLStrategySelector(
        asset_class="forex",
        automation_level=2,  # Automated HPO
        validation_method="purged_kfold",
        optimization_metric="sortino_ratio",
    )

    selector_hpo.fit(X_train, y_train)
    test_metrics_hpo = selector_hpo.evaluate(X_test, y_test)
    print(f"\nTest Set Performance: {test_metrics_hpo}")


if __name__ == "__main__":
    main()
