"""Neural Architecture Search (NAS) module."""

from typing import List, Dict, Any, Callable, Optional, Tuple
import numpy as np
from ..architectures.base import Architecture


class ArchitectureSearch:
    """
    Neural Architecture Search for finding optimal model architecture.

    Supports sequential and parallel search strategies.
    """

    def __init__(
        self,
        architectures: List[Architecture] = None,
        objective_metric: str = "sharpe_ratio",
        direction: str = "maximize",
        n_trials: int = 50,
        timeout: Optional[int] = None,
    ):
        """
        Initialize architecture search.

        Args:
            architectures: List of architectures to search
            objective_metric: Metric to optimize
            direction: 'maximize' or 'minimize'
            n_trials: Number of trials
            timeout: Timeout in seconds
        """
        self.architectures = architectures or [
            Architecture.LSTM,
            Architecture.GRU,
            Architecture.TRANSFORMER,
            Architecture.CNN,
            Architecture.HYBRID_CNN_LSTM,
        ]
        self.objective_metric = objective_metric
        self.direction = direction
        self.n_trials = n_trials
        self.timeout = timeout

        self.results: List[Dict[str, Any]] = []
        self.best_architecture: Optional[Architecture] = None
        self.best_score: Optional[float] = None

    def search(
        self,
        evaluate_fn: Callable[[Architecture], float],
        method: str = "sequential",
    ) -> Tuple[Architecture, float]:
        """
        Search for best architecture.

        Args:
            evaluate_fn: Function that evaluates an architecture
            method: Search method ('sequential', 'parallel', 'tournament')

        Returns:
            Tuple of (best_architecture, best_score)
        """
        if method == "sequential":
            return self._sequential_search(evaluate_fn)
        elif method == "parallel":
            return self._parallel_search(evaluate_fn)
        elif method == "tournament":
            return self._tournament_search(evaluate_fn)
        else:
            raise ValueError(f"Unknown search method: {method}")

    def _sequential_search(
        self, evaluate_fn: Callable[[Architecture], float]
    ) -> Tuple[Architecture, float]:
        """Sequential architecture search."""
        best_arch = None
        best_score = -np.inf if self.direction == "maximize" else np.inf

        for arch in self.architectures:
            print(f"Evaluating architecture: {arch.value}")

            # Evaluate architecture
            score = evaluate_fn(arch)

            # Store result
            self.results.append(
                {
                    "architecture": arch,
                    "score": score,
                    "metric": self.objective_metric,
                }
            )

            # Update best
            is_better = (
                score > best_score
                if self.direction == "maximize"
                else score < best_score
            )

            if is_better:
                best_score = score
                best_arch = arch

        self.best_architecture = best_arch
        self.best_score = best_score

        return best_arch, best_score

    def _parallel_search(
        self, evaluate_fn: Callable[[Architecture], float]
    ) -> Tuple[Architecture, float]:
        """
        Parallel architecture search.

        Note: Actual parallelization would require multiprocessing/threading.
        This is a placeholder for the interface.
        """
        # For now, fall back to sequential
        # In production, this would use multiprocessing
        return self._sequential_search(evaluate_fn)

    def _tournament_search(
        self, evaluate_fn: Callable[[Architecture], float], tournament_size: int = 3
    ) -> Tuple[Architecture, float]:
        """
        Tournament-style architecture search.

        Randomly samples architectures and competes them in tournaments.
        """
        best_arch = None
        best_score = -np.inf if self.direction == "maximize" else np.inf

        for trial in range(self.n_trials):
            # Random tournament
            tournament = np.random.choice(
                self.architectures, size=min(tournament_size, len(self.architectures)), replace=False
            )

            # Evaluate tournament participants
            tournament_results = []
            for arch in tournament:
                score = evaluate_fn(arch)
                tournament_results.append((arch, score))

                # Store result
                self.results.append(
                    {
                        "architecture": arch,
                        "score": score,
                        "metric": self.objective_metric,
                        "trial": trial,
                    }
                )

            # Find tournament winner
            if self.direction == "maximize":
                winner_arch, winner_score = max(tournament_results, key=lambda x: x[1])
            else:
                winner_arch, winner_score = min(tournament_results, key=lambda x: x[1])

            # Update global best
            is_better = (
                winner_score > best_score
                if self.direction == "maximize"
                else winner_score < best_score
            )

            if is_better:
                best_score = winner_score
                best_arch = winner_arch

        self.best_architecture = best_arch
        self.best_score = best_score

        return best_arch, best_score

    def get_search_results(self) -> List[Dict[str, Any]]:
        """Get all search results."""
        return self.results

    def get_architecture_ranking(self) -> List[Tuple[Architecture, float]]:
        """Get architectures ranked by performance."""
        # Group by architecture and average scores
        arch_scores = {}

        for result in self.results:
            arch = result["architecture"]
            score = result["score"]

            if arch not in arch_scores:
                arch_scores[arch] = []

            arch_scores[arch].append(score)

        # Calculate average scores
        arch_avg = [
            (arch, np.mean(scores)) for arch, scores in arch_scores.items()
        ]

        # Sort
        reverse = self.direction == "maximize"
        arch_avg.sort(key=lambda x: x[1], reverse=reverse)

        return arch_avg
