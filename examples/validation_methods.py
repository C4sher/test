"""
Validation Methods Example

Demonstrate different validation approaches for time series.
"""

import numpy as np
from automl_strategies.validation import (
    WalkForwardValidation,
    TimeSeriesKFold,
    PurgedKFold,
    CombinatorialPurgedCV,
)


def visualize_splits(splits, n_samples, method_name):
    """Visualize train/test splits."""
    print(f"\n{'=' * 80}")
    print(f"{method_name}")
    print(f"{'=' * 80}")
    print(f"Total samples: {n_samples}")
    print(f"Number of splits: {len(splits)}\n")

    for i, (train_idx, test_idx) in enumerate(splits):
        print(f"Split {i + 1}:")
        print(f"  Train: {len(train_idx)} samples (indices {train_idx[0]}-{train_idx[-1]})")
        print(f"  Test:  {len(test_idx)} samples (indices {test_idx[0]}-{test_idx[-1]})")

        # Simple visualization
        timeline = ["-"] * n_samples
        for idx in train_idx:
            timeline[idx] = "T"
        for idx in test_idx:
            timeline[idx] = "V"

        # Show first 100 characters
        print(f"  Timeline: {''.join(timeline[:100])}")
        if n_samples > 100:
            print(f"            ... ({n_samples - 100} more)")
        print()


def main():
    print("\n" + "=" * 80)
    print("AutoML Trading Strategies - Validation Methods")
    print("=" * 80)

    # Generate sample data
    n_samples = 252  # 1 year of daily data
    X = np.random.randn(n_samples, 10)
    y = np.random.randn(n_samples)

    # 1. Walk-Forward Validation
    wf = WalkForwardValidation(n_splits=5, test_size=0.2)
    wf_splits = wf.split(X, y)
    visualize_splits(wf_splits, n_samples, "Walk-Forward Validation")

    # 2. Time Series K-Fold
    tskf = TimeSeriesKFold(n_splits=5)
    tskf_splits = tskf.split(X, y)
    visualize_splits(tskf_splits, n_samples, "Time Series K-Fold")

    # 3. Purged K-Fold
    pkf = PurgedKFold(n_splits=5, purge_length=5, embargo_length=3)
    pkf_splits = pkf.split(X, y)
    visualize_splits(pkf_splits, n_samples, "Purged K-Fold")

    # 4. Combinatorial Purged CV
    cpcv = CombinatorialPurgedCV(n_splits=4, purge_length=5, embargo_length=3, n_test_groups=2)
    cpcv_splits = cpcv.split(X, y)
    visualize_splits(cpcv_splits[:5], n_samples, "Combinatorial Purged CV (first 5 splits)")

    # Comparison
    print(f"\n{'=' * 80}")
    print("COMPARISON")
    print(f"{'=' * 80}\n")

    methods = {
        "Walk-Forward": wf_splits,
        "Time Series K-Fold": tskf_splits,
        "Purged K-Fold": pkf_splits,
        "Combinatorial CV": cpcv_splits,
    }

    print(f"{'Method':<25} {'Splits':<10} {'Avg Train':<15} {'Avg Test':<15} {'Prevents Leakage'}")
    print("-" * 80)

    for name, splits in methods.items():
        avg_train = np.mean([len(train) for train, _ in splits])
        avg_test = np.mean([len(test) for _, test in splits])
        prevents_leakage = "Yes" if "Purged" in name or "Walk" in name else "Partial"

        print(
            f"{name:<25} {len(splits):<10} {avg_train:<15.0f} {avg_test:<15.0f} {prevents_leakage}"
        )

    # Recommendations
    print(f"\n\n{'=' * 80}")
    print("RECOMMENDATIONS")
    print(f"{'=' * 80}\n")

    recommendations = {
        "Walk-Forward": "Best for simulating live trading; most realistic",
        "Time Series K-Fold": "Good for model selection; more data usage",
        "Purged K-Fold": "Essential for overlapping labels; prevents leakage",
        "Combinatorial CV": "Maximum robustness; use for critical decisions",
    }

    for method, rec in recommendations.items():
        print(f"{method}:")
        print(f"  → {rec}\n")


if __name__ == "__main__":
    main()
