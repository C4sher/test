"""Automated feature selection module."""

import numpy as np
from typing import List, Tuple, Optional
from sklearn.feature_selection import (
    mutual_info_regression,
    SelectKBest,
    RFE,
    SelectFromModel,
)
from sklearn.ensemble import RandomForestRegressor


class AutoFeatureSelector:
    """
    Automated feature selection.

    Supports multiple feature selection methods.
    """

    def __init__(
        self,
        method: str = "mutual_info",
        n_features: Optional[int] = None,
        threshold: Optional[float] = None,
    ):
        """
        Initialize feature selector.

        Args:
            method: Selection method ('mutual_info', 'rfe', 'tree_based', 'lasso')
            n_features: Number of features to select (None = auto)
            threshold: Importance threshold for selection
        """
        self.method = method
        self.n_features = n_features
        self.threshold = threshold
        self.selected_features: Optional[List[int]] = None
        self.feature_importances: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "AutoFeatureSelector":
        """
        Fit feature selector.

        Args:
            X: Feature matrix
            y: Target variable

        Returns:
            Self
        """
        if self.method == "mutual_info":
            self._mutual_info_selection(X, y)

        elif self.method == "rfe":
            self._rfe_selection(X, y)

        elif self.method == "tree_based":
            self._tree_based_selection(X, y)

        elif self.method == "lasso":
            self._lasso_selection(X, y)

        else:
            raise ValueError(f"Unknown selection method: {self.method}")

        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform features by selecting top features.

        Args:
            X: Feature matrix

        Returns:
            Selected features
        """
        if self.selected_features is None:
            raise ValueError("Must call fit() before transform()")

        return X[:, self.selected_features]

    def fit_transform(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Fit and transform."""
        self.fit(X, y)
        return self.transform(X)

    def _mutual_info_selection(self, X: np.ndarray, y: np.ndarray):
        """Mutual information based selection."""
        # Calculate mutual information
        mi_scores = mutual_info_regression(X, y, random_state=42)
        self.feature_importances = mi_scores

        # Select features
        if self.n_features is not None:
            # Select top K
            n_select = min(self.n_features, len(mi_scores))
            top_indices = np.argsort(mi_scores)[-n_select:]
        else:
            # Select by threshold
            threshold = self.threshold or np.median(mi_scores)
            top_indices = np.where(mi_scores >= threshold)[0]

        self.selected_features = sorted(top_indices.tolist())

    def _rfe_selection(self, X: np.ndarray, y: np.ndarray):
        """Recursive Feature Elimination."""
        # Use random forest as estimator
        estimator = RandomForestRegressor(n_estimators=100, random_state=42)

        # Determine number of features
        n_select = self.n_features or max(X.shape[1] // 2, 1)

        # Perform RFE
        rfe = RFE(estimator, n_features_to_select=n_select)
        rfe.fit(X, y)

        # Get selected features
        self.selected_features = np.where(rfe.support_)[0].tolist()
        self.feature_importances = rfe.ranking_

    def _tree_based_selection(self, X: np.ndarray, y: np.ndarray):
        """Tree-based feature importance selection."""
        # Train random forest
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(X, y)

        # Get importances
        importances = rf.feature_importances_
        self.feature_importances = importances

        # Select features
        if self.n_features is not None:
            n_select = min(self.n_features, len(importances))
            top_indices = np.argsort(importances)[-n_select:]
        else:
            threshold = self.threshold or np.median(importances)
            top_indices = np.where(importances >= threshold)[0]

        self.selected_features = sorted(top_indices.tolist())

    def _lasso_selection(self, X: np.ndarray, y: np.ndarray):
        """LASSO-based selection."""
        from sklearn.linear_model import LassoCV

        # Fit LASSO with cross-validation
        lasso = LassoCV(cv=5, random_state=42)
        lasso.fit(X, y)

        # Get coefficients
        coef = np.abs(lasso.coef_)
        self.feature_importances = coef

        # Select non-zero features
        if self.n_features is not None:
            n_select = min(self.n_features, len(coef))
            top_indices = np.argsort(coef)[-n_select:]
        else:
            threshold = self.threshold or 0.0
            top_indices = np.where(coef > threshold)[0]

        self.selected_features = sorted(top_indices.tolist())

    def get_feature_importances(self) -> Optional[np.ndarray]:
        """Get feature importance scores."""
        return self.feature_importances

    def get_selected_features(self) -> Optional[List[int]]:
        """Get selected feature indices."""
        return self.selected_features
