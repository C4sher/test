"""Base classes for validation methods."""

from enum import Enum
from typing import List, Tuple, Dict, Optional
from pydantic import BaseModel, Field
import numpy as np


class ValidationMethod(str, Enum):
    """Supported validation methods."""

    WALK_FORWARD = "walk_forward"
    TIME_SERIES_KFOLD = "time_series_kfold"
    PURGED_KFOLD = "purged_kfold"
    COMBINATORIAL_PURGED_CV = "combinatorial_purged_cv"
    EXPANDING_WINDOW = "expanding_window"


class ValidationConfig(BaseModel):
    """Base configuration for validation methods."""

    method: ValidationMethod
    description: str
    n_splits: int = 5
    test_size: Optional[float] = None
    gap: int = 0  # Gap between train and test
    purge_length: int = 0  # For purged validation
    embargo_length: int = 0  # For embargo period

    # Characteristics
    prevents_lookahead_bias: bool = True
    handles_autocorrelation: bool = False
    computational_cost: str = "medium"  # low, medium, high

    metadata: Dict = Field(default_factory=dict)

    class Config:
        use_enum_values = True


class BaseValidator:
    """Base class for all validators."""

    def __init__(self, config: ValidationConfig):
        self.config = config

    def split(
        self, X: np.ndarray, y: np.ndarray = None
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate train/test splits.

        Args:
            X: Input features
            y: Target variable (optional)

        Returns:
            List of (train_idx, test_idx) tuples
        """
        raise NotImplementedError("Subclasses must implement split()")

    def get_n_splits(self) -> int:
        """Get number of splits."""
        return self.config.n_splits

    def validate_params(self, n_samples: int):
        """Validate configuration parameters."""
        if self.config.n_splits < 2:
            raise ValueError("n_splits must be at least 2")

        if self.config.test_size is not None:
            if not 0 < self.config.test_size < 1:
                raise ValueError("test_size must be between 0 and 1")

        if self.config.gap < 0:
            raise ValueError("gap must be non-negative")

        if n_samples < self.config.n_splits:
            raise ValueError(
                f"n_samples ({n_samples}) must be >= n_splits ({self.config.n_splits})"
            )
