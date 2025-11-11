"""Base classes for automation levels."""

from enum import Enum
from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field


class AutomationLevel(int, Enum):
    """
    Levels of automation in the AutoML pipeline.

    Level 0: Manual - User configures everything
    Level 1: Semi-automated - Provides suggestions, user decides
    Level 2: Automated HPO - Automated hyperparameter tuning
    Level 3: Full AutoML - Complete automation including architecture search
    """

    MANUAL = 0
    SEMI_AUTOMATED = 1
    AUTOMATED_HPO = 2
    FULL_AUTOML = 3


class AutomationConfig(BaseModel):
    """Configuration for automation settings."""

    level: AutomationLevel
    description: str

    # Hyperparameter tuning settings
    enable_hpo: bool = False
    hpo_trials: int = 100
    hpo_timeout: Optional[int] = None  # seconds
    hpo_method: str = "optuna"  # optuna, random, grid

    # Architecture search settings
    enable_nas: bool = False
    nas_trials: int = 50
    nas_timeout: Optional[int] = None
    nas_method: str = "sequential"  # sequential, parallel

    # Feature selection settings
    enable_feature_selection: bool = False
    feature_selection_method: str = "mutual_info"
    max_features: Optional[int] = None

    # Ensemble settings
    enable_ensemble: bool = False
    ensemble_method: str = "voting"  # voting, stacking, blending
    n_ensemble_models: int = 5

    # Early stopping
    enable_early_stopping: bool = True
    patience: int = 10
    min_delta: float = 0.001

    # Resource constraints
    max_time_minutes: Optional[int] = None
    max_memory_mb: Optional[int] = None
    n_jobs: int = -1  # CPU cores to use

    # Optimization target
    optimization_metric: str = "sharpe_ratio"
    optimization_direction: str = "maximize"  # maximize or minimize

    metadata: Dict = Field(default_factory=dict)

    class Config:
        use_enum_values = True


def get_automation_config(level: AutomationLevel) -> AutomationConfig:
    """Get default configuration for an automation level."""

    if level == AutomationLevel.MANUAL:
        return AutomationConfig(
            level=level,
            description="Manual configuration - user controls all settings",
            enable_hpo=False,
            enable_nas=False,
            enable_feature_selection=False,
            enable_ensemble=False,
            metadata={
                "user_control": "full",
                "recommended_for": [
                    "Experts with domain knowledge",
                    "Specific architecture requirements",
                    "Debugging and analysis",
                ],
            },
        )

    elif level == AutomationLevel.SEMI_AUTOMATED:
        return AutomationConfig(
            level=level,
            description="Semi-automated - provides suggestions for user to approve",
            enable_hpo=False,
            enable_nas=False,
            enable_feature_selection=True,
            feature_selection_method="mutual_info",
            enable_ensemble=False,
            metadata={
                "user_control": "high",
                "provides": [
                    "Feature suggestions",
                    "Architecture recommendations",
                    "Hyperparameter suggestions",
                ],
                "recommended_for": [
                    "Users learning AutoML",
                    "Iterative development",
                    "Custom requirements",
                ],
            },
        )

    elif level == AutomationLevel.AUTOMATED_HPO:
        return AutomationConfig(
            level=level,
            description="Automated hyperparameter optimization",
            enable_hpo=True,
            hpo_trials=100,
            hpo_method="optuna",
            enable_nas=False,
            enable_feature_selection=True,
            feature_selection_method="recursive_elimination",
            enable_ensemble=True,
            ensemble_method="voting",
            n_ensemble_models=3,
            enable_early_stopping=True,
            patience=10,
            metadata={
                "user_control": "medium",
                "automates": [
                    "Hyperparameter tuning",
                    "Feature selection",
                    "Ensemble creation",
                ],
                "recommended_for": [
                    "Production deployments",
                    "Performance optimization",
                    "Quick prototyping",
                ],
            },
        )

    elif level == AutomationLevel.FULL_AUTOML:
        return AutomationConfig(
            level=level,
            description="Full AutoML with architecture search",
            enable_hpo=True,
            hpo_trials=200,
            hpo_method="optuna",
            enable_nas=True,
            nas_trials=50,
            nas_method="sequential",
            enable_feature_selection=True,
            feature_selection_method="tree_based",
            enable_ensemble=True,
            ensemble_method="stacking",
            n_ensemble_models=5,
            enable_early_stopping=True,
            patience=15,
            max_time_minutes=360,  # 6 hours default
            metadata={
                "user_control": "minimal",
                "automates": [
                    "Architecture selection",
                    "Hyperparameter tuning",
                    "Feature engineering",
                    "Ensemble creation",
                    "Model selection",
                ],
                "recommended_for": [
                    "Maximum performance",
                    "Exploratory analysis",
                    "Competitions",
                ],
            },
        )

    else:
        raise ValueError(f"Unknown automation level: {level}")
