"""CVRP evaluator."""

from __future__ import annotations

import numpy as np

from heurkit.kernels.cvrp.solution import CVRPSolution


class CVRPEvaluator:
    """Compute total route distance with implicit depot at node 0."""

    def __init__(self, distance_matrix: np.ndarray) -> None:
        self.distance_matrix = distance_matrix

    def evaluate(self, solution: CVRPSolution) -> float:
        total = 0.0
        for route in solution.routes:
            if not route:
                continue
            prev = 0
            for node in route:
                total += float(self.distance_matrix[prev, node])
                prev = node
            total += float(self.distance_matrix[prev, 0])
        return total
