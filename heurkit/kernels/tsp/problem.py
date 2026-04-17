"""TSP kernel implementation."""

from __future__ import annotations

import random
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from heurkit.core.problem import Problem
from heurkit.core.random_state import make_numpy_rng
from heurkit.kernels.tsp.constructors import (
    nearest_neighbor_constructor,
    random_constructor,
)
from heurkit.kernels.tsp.evaluator import TSPEvaluator
from heurkit.kernels.tsp.moves import InsertMove, SwapMove, TwoOptMove
from heurkit.kernels.tsp.neighbors import generate_moves
from heurkit.kernels.tsp.solution import TSPSolution
from heurkit.utils.distance import euclidean_distance_matrix

TSPMove = SwapMove | TwoOptMove | InsertMove


@dataclass(slots=True)
class TSPProblem(Problem[TSPSolution, TSPMove]):
    """Symmetric TSP with permutation representation."""

    distance_matrix: np.ndarray
    coordinates: np.ndarray | None = None
    name: str = "TSP"

    def __post_init__(self) -> None:
        if self.distance_matrix.shape[0] != self.distance_matrix.shape[1]:
            raise ValueError("distance_matrix must be square")
        self.evaluator = TSPEvaluator(self.distance_matrix)

    @classmethod
    def from_coordinates(cls, coords: list[tuple[float, float]] | np.ndarray) -> "TSPProblem":
        arr = np.asarray(coords, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError("coords must be shape (n, 2)")
        return cls(distance_matrix=euclidean_distance_matrix(arr), coordinates=arr)

    @classmethod
    def from_distance_matrix(cls, matrix: list[list[float]] | np.ndarray) -> "TSPProblem":
        arr = np.asarray(matrix, dtype=float)
        return cls(distance_matrix=arr)

    @classmethod
    def random_instance(
        cls,
        n_cities: int = 30,
        seed: int | None = None,
        low: float = 0.0,
        high: float = 100.0,
    ) -> "TSPProblem":
        rng = make_numpy_rng(seed)
        coords = rng.uniform(low, high, size=(n_cities, 2))
        return cls.from_coordinates(coords)

    @property
    def n_cities(self) -> int:
        return int(self.distance_matrix.shape[0])

    def construct(self, method: str, rng: random.Random) -> TSPSolution:
        if method in {"default", "nearest", "nearest_neighbor", "greedy"}:
            return nearest_neighbor_constructor(self.distance_matrix, rng)
        if method in {"random", "random_tour"}:
            return random_constructor(self.n_cities, rng)
        raise ValueError(f"Unknown TSP constructor: {method}")

    def evaluate(self, solution: TSPSolution) -> float:
        return self.evaluator.evaluate(solution)

    def is_feasible(self, solution: TSPSolution) -> bool:
        tour = solution.tour
        return len(tour) == self.n_cities and set(tour) == set(range(self.n_cities))

    def iter_moves(self, solution: TSPSolution, rng: random.Random) -> Iterable[TSPMove]:
        return generate_moves(len(solution.tour), rng=rng)

    def apply_move(self, solution: TSPSolution, move: TSPMove) -> TSPSolution:
        tour = list(solution.tour)

        if isinstance(move, SwapMove):
            tour[move.i], tour[move.j] = tour[move.j], tour[move.i]
        elif isinstance(move, TwoOptMove):
            i, j = sorted((move.i, move.j))
            tour[i : j + 1] = reversed(tour[i : j + 1])
        elif isinstance(move, InsertMove):
            node = tour.pop(move.i)
            tour.insert(move.j, node)
        else:
            raise TypeError(f"Unsupported TSP move type: {type(move)!r}")

        return TSPSolution(tuple(tour))
