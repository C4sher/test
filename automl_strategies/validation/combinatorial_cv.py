"""Combinatorial Purged Cross-Validation."""

import numpy as np
from typing import List, Tuple, Optional
from itertools import combinations
from .base import ValidationMethod, ValidationConfig, BaseValidator


class CombinatorialPurgedCVConfig(ValidationConfig):
    """Configuration for Combinatorial Purged CV."""

    def __init__(self, **kwargs):
        super().__init__(
            method=ValidationMethod.COMBINATORIAL_PURGED_CV,
            description="Combinatorial purged CV for maximum data usage",
            n_splits=kwargs.get("n_splits", 5),
            purge_length=kwargs.get("purge_length", 0),
            embargo_length=kwargs.get("embargo_length", 0),
            prevents_lookahead_bias=True,
            handles_autocorrelation=True,
            computational_cost="high",
            metadata={
                "advantages": [
                    "Maximum data utilization",
                    "All combinations tested",
                    "Robust performance estimation",
                    "Handles overlapping labels",
                ],
                "disadvantages": [
                    "Very computationally expensive",
                    "Exponential number of combinations",
                    "Can be overkill for simple problems",
                ],
                "best_for": [
                    "Critical model selection",
                    "Small datasets",
                    "High-stakes deployments",
                ],
                "reference": "Advances in Financial Machine Learning by Marcos López de Prado",
            },
        )


class CombinatorialPurgedCV(BaseValidator):
    """
    Combinatorial Purged Cross-Validation.

    Generates all possible combinations of test sets and properly purges
    overlapping training samples. More exhaustive than regular K-Fold.
    """

    def __init__(
        self,
        config: CombinatorialPurgedCVConfig = None,
        times: Optional[np.ndarray] = None,
        n_test_groups: int = 2,
        **kwargs,
    ):
        if config is None:
            config = CombinatorialPurgedCVConfig(**kwargs)
        super().__init__(config)
        self.times = times
        self.n_test_groups = n_test_groups  # Number of groups to combine for test

    def split(
        self, X: np.ndarray, y: np.ndarray = None
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Generate combinatorial purged CV splits."""
        n_samples = len(X)
        self.validate_params(n_samples)

        # If no times provided, assume non-overlapping labels
        if self.times is None:
            self.times = np.arange(n_samples)

        # Divide data into groups
        indices = np.arange(n_samples)
        group_size = n_samples // self.config.n_splits
        groups = []

        for i in range(self.config.n_splits):
            start = i * group_size
            end = (i + 1) * group_size if i < self.config.n_splits - 1 else n_samples
            groups.append(indices[start:end])

        # Generate all combinations of test groups
        splits = []
        test_combinations = combinations(range(self.config.n_splits), self.n_test_groups)

        for test_group_indices in test_combinations:
            # Combine selected groups for test set
            test_idx = np.concatenate([groups[i] for i in test_group_indices])
            test_idx = np.sort(test_idx)

            # Remaining groups form training set
            train_groups = [
                i for i in range(self.config.n_splits) if i not in test_group_indices
            ]
            train_idx = np.concatenate([groups[i] for i in train_groups])
            train_idx = np.sort(train_idx)

            # Apply purging
            if self.config.purge_length > 0:
                train_idx = self._purge_train_set(train_idx, test_idx)

            # Apply embargo
            if self.config.embargo_length > 0:
                train_idx = self._apply_embargo(train_idx, test_idx)

            if len(train_idx) > 0:
                splits.append((train_idx, test_idx))

        return splits

    def _purge_train_set(
        self, train_idx: np.ndarray, test_idx: np.ndarray
    ) -> np.ndarray:
        """Purge training samples that overlap with test set."""
        test_times_start = self.times[test_idx].min()
        test_times_end = self.times[test_idx].max()

        # Remove training samples that overlap
        mask = (self.times[train_idx] + self.config.purge_length < test_times_start) | (
            self.times[train_idx] > test_times_end
        )

        return train_idx[mask]

    def _apply_embargo(
        self, train_idx: np.ndarray, test_idx: np.ndarray
    ) -> np.ndarray:
        """Apply embargo period."""
        test_start = test_idx.min()
        embargo_start = test_start - self.config.embargo_length

        mask = (train_idx < embargo_start) | (train_idx > test_idx.max())

        return train_idx[mask]

    def get_n_splits(self) -> int:
        """Get number of splits (combinations)."""
        from math import comb

        return comb(self.config.n_splits, self.n_test_groups)
