"""
Asset Class Comparison Example

Compare different asset classes and their recommended configurations.
"""

import numpy as np
from automl_strategies.asset_classes import (
    AssetClass,
    EquitiesConfig,
    CryptoConfig,
    ForexConfig,
    CommoditiesConfig,
    FixedIncomeConfig,
    DerivativesConfig,
)


def print_asset_class_info(config):
    """Print asset class configuration details."""
    print(f"\n{'=' * 80}")
    print(f"Asset Class: {config.name.upper()}")
    print(f"{'=' * 80}")
    print(f"\nDescription: {config.description}")

    print(f"\nTypical Features ({len(config.typical_features)}):")
    for feature in config.typical_features[:5]:
        print(f"  - {feature}")
    if len(config.typical_features) > 5:
        print(f"  ... and {len(config.typical_features) - 5} more")

    print(f"\nPreferred Architectures:")
    for arch in config.preferred_architectures:
        print(f"  - {arch}")

    print(f"\nData Configuration:")
    print(f"  Frequency: {config.data_frequency}")
    print(f"  Lookback Period: {config.lookback_period}")
    print(f"  Transaction Costs: {config.transaction_costs * 10000:.1f} bps")
    print(f"  Minimum Samples: {config.min_samples}")

    print(f"\nMetadata:")
    for key, value in config.metadata.items():
        print(f"  {key}: {value}")


def main():
    print("\n" + "=" * 80)
    print("AutoML Trading Strategies - Asset Class Comparison")
    print("=" * 80)

    # Initialize all asset class configurations
    configs = {
        "Equities": EquitiesConfig(),
        "Crypto": CryptoConfig(),
        "Forex": ForexConfig(),
        "Commodities": CommoditiesConfig(),
        "Fixed Income": FixedIncomeConfig(),
        "Derivatives": DerivativesConfig(),
    }

    # Print information for each asset class
    for name, config in configs.items():
        print_asset_class_info(config)

    # Comparison table
    print(f"\n\n{'=' * 80}")
    print("COMPARISON TABLE")
    print(f"{'=' * 80}\n")

    print(f"{'Asset Class':<20} {'Frequency':<12} {'Lookback':<10} {'Cost (bps)':<12} {'Main Architecture'}")
    print("-" * 80)

    for name, config in configs.items():
        print(
            f"{name:<20} "
            f"{config.data_frequency:<12} "
            f"{config.lookback_period:<10} "
            f"{config.transaction_costs * 10000:<12.1f} "
            f"{config.preferred_architectures[0]}"
        )


if __name__ == "__main__":
    main()
