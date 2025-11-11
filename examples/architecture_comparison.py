"""
Neural Architecture Comparison Example

Compare different neural architectures and their characteristics.
"""

from automl_strategies.architectures import Architecture
from automl_strategies.architectures.lstm import LSTMConfig
from automl_strategies.architectures.gru import GRUConfig
from automl_strategies.architectures.transformer import TransformerConfig
from automl_strategies.architectures.cnn import CNNConfig
from automl_strategies.architectures.hybrid import HybridCNNLSTMConfig


def print_architecture_info(config):
    """Print architecture configuration details."""
    print(f"\n{'=' * 80}")
    print(f"Architecture: {config.name.upper()}")
    print(f"{'=' * 80}")
    print(f"\nDescription: {config.description}")

    print(f"\nConfiguration:")
    print(f"  Hidden Size: {config.hidden_size}")
    print(f"  Num Layers: {config.num_layers}")
    print(f"  Dropout: {config.dropout}")

    print(f"\nPerformance Characteristics:")
    print(f"  Training Speed: {config.training_speed}")
    print(f"  Inference Speed: {config.inference_speed}")
    print(f"  Memory Usage: {config.memory_usage}")

    print(f"\nCapabilities:")
    print(f"  Best for Sequences: {config.best_for_sequences}")
    print(f"  Best for Patterns: {config.best_for_patterns}")
    print(f"  Handles Long Sequences: {config.handles_long_sequences}")
    print(f"  Captures Attention: {config.captures_attention}")

    if "advantages" in config.metadata:
        print(f"\nAdvantages:")
        for adv in config.metadata["advantages"]:
            print(f"  + {adv}")

    if "disadvantages" in config.metadata:
        print(f"\nDisadvantages:")
        for dis in config.metadata["disadvantages"]:
            print(f"  - {dis}")

    if "typical_use_cases" in config.metadata:
        print(f"\nTypical Use Cases:")
        for use_case in config.metadata["typical_use_cases"]:
            print(f"  • {use_case}")


def main():
    print("\n" + "=" * 80)
    print("AutoML Trading Strategies - Architecture Comparison")
    print("=" * 80)

    # Initialize all architecture configurations
    input_size = 10

    configs = {
        "LSTM": LSTMConfig(input_size=input_size),
        "GRU": GRUConfig(input_size=input_size),
        "Transformer": TransformerConfig(input_size=input_size),
        "CNN": CNNConfig(input_size=input_size),
        "Hybrid CNN-LSTM": HybridCNNLSTMConfig(input_size=input_size),
    }

    # Print information for each architecture
    for name, config in configs.items():
        print_architecture_info(config)

    # Comparison table
    print(f"\n\n{'=' * 80}")
    print("COMPARISON TABLE")
    print(f"{'=' * 80}\n")

    print(
        f"{'Architecture':<20} {'Speed':<10} {'Memory':<10} {'Sequences':<10} {'Patterns':<10} {'Attention'}"
    )
    print("-" * 80)

    for name, config in configs.items():
        print(
            f"{name:<20} "
            f"{config.training_speed:<10} "
            f"{config.memory_usage:<10} "
            f"{'Yes' if config.best_for_sequences else 'No':<10} "
            f"{'Yes' if config.best_for_patterns else 'No':<10} "
            f"{'Yes' if config.captures_attention else 'No'}"
        )

    # Recommendations
    print(f"\n\n{'=' * 80}")
    print("RECOMMENDATIONS BY USE CASE")
    print(f"{'=' * 80}\n")

    recommendations = {
        "High-frequency trading": ["GRU", "CNN"],
        "Long-term trend prediction": ["LSTM", "Transformer"],
        "Pattern recognition": ["CNN", "Hybrid CNN-LSTM"],
        "Multi-asset portfolio": ["Transformer"],
        "Resource-constrained": ["GRU", "CNN"],
        "Maximum accuracy": ["Transformer", "Hybrid CNN-LSTM"],
    }

    for use_case, archs in recommendations.items():
        print(f"{use_case}:")
        for arch in archs:
            print(f"  → {arch}")
        print()


if __name__ == "__main__":
    main()
