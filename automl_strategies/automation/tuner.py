"""Hyperparameter tuning module."""

import optuna
from typing import Dict, Any, Callable, Optional
import numpy as np
from ..metrics.base import PerformanceMetrics


class HyperparameterTuner:
    """
    Automated hyperparameter tuning using Optuna.

    Supports various optimization algorithms and pruning strategies.
    """

    def __init__(
        self,
        objective_metric: str = "sharpe_ratio",
        direction: str = "maximize",
        n_trials: int = 100,
        timeout: Optional[int] = None,
        n_jobs: int = 1,
    ):
        """
        Initialize hyperparameter tuner.

        Args:
            objective_metric: Metric to optimize
            direction: 'maximize' or 'minimize'
            n_trials: Number of optimization trials
            timeout: Timeout in seconds
            n_jobs: Number of parallel jobs
        """
        self.objective_metric = objective_metric
        self.direction = direction
        self.n_trials = n_trials
        self.timeout = timeout
        self.n_jobs = n_jobs
        self.study: Optional[optuna.Study] = None
        self.best_params: Optional[Dict] = None

    def optimize(
        self,
        search_space: Dict[str, Any],
        objective_fn: Callable,
    ) -> Dict[str, Any]:
        """
        Run hyperparameter optimization.

        Args:
            search_space: Dictionary defining parameter search space
            objective_fn: Function to optimize (takes params, returns metric)

        Returns:
            Best parameters found
        """
        # Create study
        self.study = optuna.create_study(
            direction=self.direction,
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner(),
        )

        # Define objective wrapper
        def objective(trial: optuna.Trial) -> float:
            # Sample parameters from search space
            params = self._sample_params(trial, search_space)

            # Evaluate objective
            return objective_fn(params)

        # Optimize
        self.study.optimize(
            objective,
            n_trials=self.n_trials,
            timeout=self.timeout,
            n_jobs=self.n_jobs,
            show_progress_bar=True,
        )

        # Store best parameters
        self.best_params = self.study.best_params

        return self.best_params

    def _sample_params(
        self, trial: optuna.Trial, search_space: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Sample parameters from search space."""
        params = {}

        for param_name, param_config in search_space.items():
            if isinstance(param_config, list):
                # Categorical
                params[param_name] = trial.suggest_categorical(param_name, param_config)

            elif isinstance(param_config, dict):
                param_type = param_config.get("type", "float")

                if param_type == "float":
                    params[param_name] = trial.suggest_float(
                        param_name,
                        param_config["low"],
                        param_config["high"],
                        log=param_config.get("log", False),
                    )

                elif param_type == "int":
                    params[param_name] = trial.suggest_int(
                        param_name,
                        param_config["low"],
                        param_config["high"],
                        log=param_config.get("log", False),
                    )

                elif param_type == "categorical":
                    params[param_name] = trial.suggest_categorical(
                        param_name, param_config["choices"]
                    )

        return params

    def get_optimization_history(self) -> Dict[str, Any]:
        """Get optimization history."""
        if self.study is None:
            return {}

        return {
            "best_value": self.study.best_value,
            "best_params": self.study.best_params,
            "best_trial": self.study.best_trial.number,
            "n_trials": len(self.study.trials),
            "optimization_history": [
                {"trial": i, "value": trial.value}
                for i, trial in enumerate(self.study.trials)
            ],
        }

    def get_param_importances(self) -> Dict[str, float]:
        """Get parameter importance scores."""
        if self.study is None or len(self.study.trials) < 2:
            return {}

        try:
            importance = optuna.importance.get_param_importances(self.study)
            return importance
        except:
            return {}


def get_default_search_space(architecture: str) -> Dict[str, Any]:
    """Get default hyperparameter search space for an architecture."""

    search_spaces = {
        "lstm": {
            "hidden_size": {"type": "categorical", "choices": [64, 128, 256, 512]},
            "num_layers": {"type": "int", "low": 1, "high": 4},
            "dropout": {"type": "float", "low": 0.1, "high": 0.5},
            "learning_rate": {"type": "float", "low": 1e-5, "high": 1e-2, "log": True},
            "weight_decay": {"type": "float", "low": 1e-6, "high": 1e-3, "log": True},
            "batch_size": {"type": "categorical", "choices": [32, 64, 128, 256]},
        },
        "gru": {
            "hidden_size": {"type": "categorical", "choices": [64, 128, 256, 512]},
            "num_layers": {"type": "int", "low": 1, "high": 3},
            "dropout": {"type": "float", "low": 0.1, "high": 0.4},
            "learning_rate": {"type": "float", "low": 1e-5, "high": 1e-2, "log": True},
            "weight_decay": {"type": "float", "low": 1e-6, "high": 1e-3, "log": True},
            "batch_size": {"type": "categorical", "choices": [32, 64, 128, 256]},
        },
        "transformer": {
            "hidden_size": {"type": "categorical", "choices": [128, 256, 512]},
            "num_layers": {"type": "int", "low": 2, "high": 6},
            "num_heads": {"type": "categorical", "choices": [4, 8, 16]},
            "dim_feedforward": {"type": "categorical", "choices": [256, 512, 1024, 2048]},
            "dropout": {"type": "float", "low": 0.1, "high": 0.3},
            "learning_rate": {"type": "float", "low": 1e-5, "high": 5e-4, "log": True},
            "weight_decay": {"type": "float", "low": 1e-6, "high": 1e-4, "log": True},
            "batch_size": {"type": "categorical", "choices": [16, 32, 64, 128]},
        },
        "cnn": {
            "num_layers": {"type": "int", "low": 2, "high": 4},
            "num_filters": {"type": "categorical", "choices": [[32, 64], [64, 128, 256], [128, 256, 512]]},
            "kernel_size": {"type": "categorical", "choices": [[3, 5, 7], [5, 7, 9], [3, 3, 3]]},
            "dropout": {"type": "float", "low": 0.2, "high": 0.4},
            "learning_rate": {"type": "float", "low": 1e-5, "high": 1e-2, "log": True},
            "batch_size": {"type": "categorical", "choices": [32, 64, 128]},
        },
    }

    return search_spaces.get(architecture, search_spaces["lstm"])
