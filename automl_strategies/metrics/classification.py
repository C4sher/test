"""Classification metrics for directional predictions."""

import numpy as np
from typing import Optional
from sklearn.metrics import (
    accuracy_score as sk_accuracy,
    precision_score as sk_precision,
    recall_score as sk_recall,
    f1_score as sk_f1,
    roc_auc_score as sk_roc_auc,
)


def accuracy(
    predictions: np.ndarray,
    actuals: np.ndarray,
    **kwargs,
) -> float:
    """
    Calculate classification accuracy.

    Args:
        predictions: Predicted labels
        actuals: True labels

    Returns:
        Accuracy score (0-1)
    """
    if len(predictions) == 0 or len(actuals) == 0:
        return 0.0

    if len(predictions) != len(actuals):
        raise ValueError("Predictions and actuals must have same length")

    return sk_accuracy(actuals, predictions)


def precision(
    predictions: np.ndarray,
    actuals: np.ndarray,
    average: str = "binary",
    **kwargs,
) -> float:
    """
    Calculate precision.

    Precision = TP / (TP + FP)

    Args:
        predictions: Predicted labels
        actuals: True labels
        average: Averaging method ('binary', 'macro', 'weighted')

    Returns:
        Precision score (0-1)
    """
    if len(predictions) == 0 or len(actuals) == 0:
        return 0.0

    if len(predictions) != len(actuals):
        raise ValueError("Predictions and actuals must have same length")

    return sk_precision(actuals, predictions, average=average, zero_division=0)


def recall(
    predictions: np.ndarray,
    actuals: np.ndarray,
    average: str = "binary",
    **kwargs,
) -> float:
    """
    Calculate recall (sensitivity).

    Recall = TP / (TP + FN)

    Args:
        predictions: Predicted labels
        actuals: True labels
        average: Averaging method ('binary', 'macro', 'weighted')

    Returns:
        Recall score (0-1)
    """
    if len(predictions) == 0 or len(actuals) == 0:
        return 0.0

    if len(predictions) != len(actuals):
        raise ValueError("Predictions and actuals must have same length")

    return sk_recall(actuals, predictions, average=average, zero_division=0)


def f1_score(
    predictions: np.ndarray,
    actuals: np.ndarray,
    average: str = "binary",
    **kwargs,
) -> float:
    """
    Calculate F1 score.

    F1 = 2 * (Precision * Recall) / (Precision + Recall)

    Args:
        predictions: Predicted labels
        actuals: True labels
        average: Averaging method ('binary', 'macro', 'weighted')

    Returns:
        F1 score (0-1)
    """
    if len(predictions) == 0 or len(actuals) == 0:
        return 0.0

    if len(predictions) != len(actuals):
        raise ValueError("Predictions and actuals must have same length")

    return sk_f1(actuals, predictions, average=average, zero_division=0)


def roc_auc(
    predictions: np.ndarray,
    actuals: np.ndarray,
    **kwargs,
) -> float:
    """
    Calculate ROC AUC score.

    Args:
        predictions: Predicted probabilities or labels
        actuals: True labels

    Returns:
        ROC AUC score (0-1)
    """
    if len(predictions) == 0 or len(actuals) == 0:
        return 0.0

    if len(predictions) != len(actuals):
        raise ValueError("Predictions and actuals must have same length")

    try:
        return sk_roc_auc(actuals, predictions)
    except ValueError:
        # Handle case where only one class is present
        return 0.5


def directional_accuracy(
    predictions: np.ndarray,
    actuals: np.ndarray,
    **kwargs,
) -> float:
    """
    Calculate directional accuracy for continuous predictions.

    Checks if prediction and actual have the same sign.

    Args:
        predictions: Predicted returns
        actuals: Actual returns

    Returns:
        Directional accuracy (0-1)
    """
    if len(predictions) == 0 or len(actuals) == 0:
        return 0.0

    if len(predictions) != len(actuals):
        raise ValueError("Predictions and actuals must have same length")

    # Check sign agreement
    correct_direction = np.sign(predictions) == np.sign(actuals)

    return np.mean(correct_direction)


def hit_ratio(
    predictions: np.ndarray,
    actuals: np.ndarray,
    threshold: float = 0.0,
    **kwargs,
) -> float:
    """
    Calculate hit ratio (percentage of profitable trades).

    Args:
        predictions: Predicted returns
        actuals: Actual returns
        threshold: Minimum return to count as 'hit'

    Returns:
        Hit ratio (0-1)
    """
    if len(predictions) == 0 or len(actuals) == 0:
        return 0.0

    if len(predictions) != len(actuals):
        raise ValueError("Predictions and actuals must have same length")

    # Only consider trades where prediction exceeds threshold
    trades = predictions != 0

    if np.sum(trades) == 0:
        return 0.0

    # Count profitable trades
    profitable = actuals[trades] > threshold

    return np.mean(profitable)
