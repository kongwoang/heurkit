"""TSP evaluator."""

from __future__ import annotations

import numpy as np

from heurkit.kernels.tsp.solution import TSPSolution


class TSPEvaluator:
    """Compute full-cycle tour distance."""

    def __init__(self, distance_matrix: np.ndarray) -> None:
        self.distance_matrix = distance_matrix

    def evaluate(self, solution: TSPSolution) -> float:
        tour = solution.tour
        n = len(tour)
        return float(
            sum(self.distance_matrix[tour[i], tour[(i + 1) % n]] for i in range(n))
        )
