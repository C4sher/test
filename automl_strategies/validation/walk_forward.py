"""Walk-forward validation for time series."""

import numpy as np
from typing import List, Tuple
from .base import ValidationMethod, ValidationConfig, BaseValidator


class WalkForwardConfig(ValidationConfig):
    """Configuration for walk-forward validation."""

    def __init__(self, **kwargs):
        super().__init__(
            method=ValidationMethod.WALK_FORWARD,
            description="Walk-forward validation simulating live trading",
            n_splits=kwargs.get("n_splits", 5),
            test_size=kwargs.get("test_size", 0.2),
            gap=kwargs.get("gap", 0),
            prevents_lookahead_bias=True,
            handles_autocorrelation=True,
            computational_cost="low",
            metadata={
                "advantages": [
                    "Most realistic for live trading",
                    "Prevents lookahead bias",
                    "Simulates actual deployment",
                    "Handles temporal dependencies",
                ],
                "disadvantages": [
                    "Limited data usage",
                    "High variance in results",
                    "Fewer splits than k-fold",
                ],
                "best_for": [
                    "All asset classes",
                    "Strategy backtesting",
                    "Model selection for deployment",
                ],
            },
        )


class WalkForwardValidation(BaseValidator):
    """
    Walk-forward validation implementation.

    Divides data into sequential chunks where each chunk uses
    past data for training and future data for testing.
    """

    def __init__(self, config: WalkForwardConfig = None, **kwargs):
        if config is None:
            config = WalkForwardConfig(**kwargs)
        super().__init__(config)

    def split(
        self, X: np.ndarray, y: np.ndarray = None
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Generate walk-forward splits."""
        n_samples = len(X)
        self.validate_params(n_samples)

        # Calculate test size
        if self.config.test_size is not None:
            test_size = int(n_samples * self.config.test_size)
        else:
            test_size = n_samples // (self.config.n_splits + 1)

        # Calculate minimum training size
        min_train_size = test_size

        splits = []

        for i in range(self.config.n_splits):
            # Calculate split points
            test_start = min_train_size + (i * test_size) + self.config.gap
            test_end = test_start + test_size

            if test_end > n_samples:
                break

            train_idx = np.arange(0, test_start - self.config.gap)
            test_idx = np.arange(test_start, test_end)

            splits.append((train_idx, test_idx))

        return splits


class ExpandingWindowValidation(BaseValidator):
    """
    Expanding window validation.

    Training set expands while test set slides forward.
    """

    def __init__(self, config: ValidationConfig = None, **kwargs):
        if config is None:
            config = ValidationConfig(
                method=ValidationMethod.EXPANDING_WINDOW,
                description="Expanding window validation",
                **kwargs,
            )
        super().__init__(config)

    def split(
        self, X: np.ndarray, y: np.ndarray = None
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Generate expanding window splits."""
        n_samples = len(X)
        self.validate_params(n_samples)

        # Calculate test size
        if self.config.test_size is not None:
            test_size = int(n_samples * self.config.test_size)
        else:
            test_size = n_samples // (self.config.n_splits + 1)

        # Initial training size
        initial_train_size = test_size

        splits = []

        for i in range(self.config.n_splits):
            test_start = initial_train_size + (i * test_size) + self.config.gap
            test_end = test_start + test_size

            if test_end > n_samples:
                break

            # Expanding training window
            train_idx = np.arange(0, test_start - self.config.gap)
            test_idx = np.arange(test_start, test_end)

            splits.append((train_idx, test_idx))

        return splits
