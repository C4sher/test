"""Time series K-Fold cross-validation."""

import numpy as np
from typing import List, Tuple
from .base import ValidationMethod, ValidationConfig, BaseValidator


class TimeSeriesKFoldConfig(ValidationConfig):
    """Configuration for time series K-Fold."""

    def __init__(self, **kwargs):
        super().__init__(
            method=ValidationMethod.TIME_SERIES_KFOLD,
            description="K-Fold cross-validation respecting temporal order",
            n_splits=kwargs.get("n_splits", 5),
            gap=kwargs.get("gap", 0),
            prevents_lookahead_bias=True,
            handles_autocorrelation=False,
            computational_cost="medium",
            metadata={
                "advantages": [
                    "More data usage than walk-forward",
                    "Multiple train/test combinations",
                    "Better variance estimation",
                    "Maintains temporal order",
                ],
                "disadvantages": [
                    "Still has some lookahead in distant folds",
                    "Not as realistic as walk-forward",
                    "Assumes stationarity",
                ],
                "best_for": [
                    "Model selection",
                    "Hyperparameter tuning",
                    "Feature engineering validation",
                ],
            },
        )


class TimeSeriesKFold(BaseValidator):
    """
    Time series K-Fold cross-validation.

    Splits data into K folds while maintaining temporal order.
    Training always uses past data relative to test data.
    """

    def __init__(self, config: TimeSeriesKFoldConfig = None, **kwargs):
        if config is None:
            config = TimeSeriesKFoldConfig(**kwargs)
        super().__init__(config)

    def split(
        self, X: np.ndarray, y: np.ndarray = None
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Generate time series K-Fold splits."""
        n_samples = len(X)
        self.validate_params(n_samples)

        # Calculate fold size
        fold_size = n_samples // self.config.n_splits
        remainder = n_samples % self.config.n_splits

        splits = []

        for i in range(self.config.n_splits):
            # Adjust fold size to distribute remainder
            current_fold_size = fold_size + (1 if i < remainder else 0)

            # Calculate test indices
            test_start = sum(
                [
                    fold_size + (1 if j < remainder else 0)
                    for j in range(i)
                ]
            )
            test_end = test_start + current_fold_size

            # Test indices
            test_idx = np.arange(test_start, test_end)

            # Train on all previous data (respecting gap)
            if test_start - self.config.gap > 0:
                train_idx = np.arange(0, test_start - self.config.gap)

                # Only add split if we have training data
                if len(train_idx) > 0:
                    splits.append((train_idx, test_idx))

        return splits
