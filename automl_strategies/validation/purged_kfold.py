"""Purged K-Fold cross-validation for financial data."""

import numpy as np
from typing import List, Tuple, Optional
from .base import ValidationMethod, ValidationConfig, BaseValidator


class PurgedKFoldConfig(ValidationConfig):
    """Configuration for Purged K-Fold validation."""

    def __init__(self, **kwargs):
        super().__init__(
            method=ValidationMethod.PURGED_KFOLD,
            description="K-Fold with purging and embargo to prevent leakage",
            n_splits=kwargs.get("n_splits", 5),
            gap=kwargs.get("gap", 0),
            purge_length=kwargs.get("purge_length", 0),
            embargo_length=kwargs.get("embargo_length", 0),
            prevents_lookahead_bias=True,
            handles_autocorrelation=True,
            computational_cost="medium",
            metadata={
                "advantages": [
                    "Prevents label leakage",
                    "Handles overlapping labels",
                    "Accounts for serial correlation",
                    "More realistic for ML in finance",
                ],
                "disadvantages": [
                    "Reduces available training data",
                    "More complex to implement",
                    "Requires careful parameter tuning",
                ],
                "best_for": [
                    "Overlapping labels",
                    "High-frequency trading",
                    "Meta-labeling strategies",
                ],
                "reference": "Advances in Financial Machine Learning by Marcos López de Prado",
            },
        )


class PurgedKFold(BaseValidator):
    """
    Purged K-Fold cross-validation.

    Implements purging and embargo to prevent label leakage in financial ML.
    - Purging: Remove training samples whose labels overlap with test set
    - Embargo: Remove training samples immediately before test set
    """

    def __init__(
        self,
        config: PurgedKFoldConfig = None,
        times: Optional[np.ndarray] = None,
        **kwargs,
    ):
        if config is None:
            config = PurgedKFoldConfig(**kwargs)
        super().__init__(config)
        self.times = times  # Event end times for purging

    def split(
        self, X: np.ndarray, y: np.ndarray = None
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Generate purged K-Fold splits."""
        n_samples = len(X)
        self.validate_params(n_samples)

        # If no times provided, assume non-overlapping labels
        if self.times is None:
            self.times = np.arange(n_samples)

        # Generate base K-Fold splits
        indices = np.arange(n_samples)
        fold_size = n_samples // self.config.n_splits

        splits = []

        for i in range(self.config.n_splits):
            # Test indices for this fold
            test_start = i * fold_size
            test_end = (
                (i + 1) * fold_size if i < self.config.n_splits - 1 else n_samples
            )
            test_idx = indices[test_start:test_end]

            # Start with all indices as training
            train_idx = np.concatenate([indices[:test_start], indices[test_end:]])

            # Apply purging: remove samples whose labels overlap with test set
            if self.config.purge_length > 0:
                train_idx = self._purge_train_set(train_idx, test_idx)

            # Apply embargo: remove samples immediately before test set
            if self.config.embargo_length > 0:
                train_idx = self._apply_embargo(train_idx, test_idx)

            if len(train_idx) > 0:
                splits.append((train_idx, test_idx))

        return splits

    def _purge_train_set(
        self, train_idx: np.ndarray, test_idx: np.ndarray
    ) -> np.ndarray:
        """
        Purge training samples that overlap with test set.

        Args:
            train_idx: Training indices
            test_idx: Test indices

        Returns:
            Purged training indices
        """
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
        """
        Apply embargo period before test set.

        Args:
            train_idx: Training indices
            test_idx: Test indices

        Returns:
            Training indices after embargo
        """
        test_start = test_idx.min()

        # Remove samples within embargo period
        embargo_start = test_start - self.config.embargo_length

        mask = (train_idx < embargo_start) | (train_idx > test_idx.max())

        return train_idx[mask]
