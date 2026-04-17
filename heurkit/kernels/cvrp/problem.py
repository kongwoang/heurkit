"""CVRP kernel implementation."""

from __future__ import annotations

import random
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from heurkit.core.problem import Problem
from heurkit.core.random_state import make_numpy_rng
from heurkit.kernels.cvrp.constructors import (
    greedy_sequential_constructor,
    random_feasible_constructor,
)
from heurkit.kernels.cvrp.evaluator import CVRPEvaluator
from heurkit.kernels.cvrp.moves import RelocateMove, SwapMove, TwoOptIntraMove
from heurkit.kernels.cvrp.neighbors import CVRPMove, generate_moves
from heurkit.kernels.cvrp.solution import CVRPSolution
from heurkit.utils.distance import euclidean_distance_matrix


@dataclass(slots=True)
class CVRPProblem(Problem[CVRPSolution, CVRPMove]):
    """Simple CVRP with capacity constraints and implicit depot."""

    coordinates: np.ndarray
    demands: tuple[int, ...]
    capacity: int
    name: str = "CVRP"

    def __post_init__(self) -> None:
        if len(self.demands) != len(self.coordinates):
            raise ValueError("demands length must match coordinates length")
        if self.demands[0] != 0:
            raise ValueError("depot demand must be 0")
        self.distance_matrix = euclidean_distance_matrix(self.coordinates)
        self.evaluator = CVRPEvaluator(self.distance_matrix)

    @classmethod
    def from_data(
        cls,
        depot: tuple[float, float],
        customers: list[tuple[float, float]],
        demands: list[int],
        capacity: int,
    ) -> "CVRPProblem":
        if len(customers) != len(demands):
            raise ValueError("customers and demands must have equal length")
        coords = np.asarray([depot, *customers], dtype=float)
        full_demands = tuple([0, *demands])
        return cls(coordinates=coords, demands=full_demands, capacity=capacity)

    @classmethod
    def random_instance(
        cls,
        n_customers: int = 25,
        seed: int | None = None,
        capacity: int = 30,
        demand_low: int = 1,
        demand_high: int = 9,
    ) -> "CVRPProblem":
        rng = make_numpy_rng(seed)
        depot = np.asarray([[50.0, 50.0]])
        customers = rng.uniform(0.0, 100.0, size=(n_customers, 2))
        demands = rng.integers(demand_low, demand_high + 1, size=n_customers)
        coords = np.concatenate([depot, customers], axis=0)
        full_demands = tuple([0, *demands.tolist()])
        return cls(coordinates=coords, demands=full_demands, capacity=capacity)

    @property
    def n_customers(self) -> int:
        return len(self.coordinates) - 1

    def route_load(self, route: tuple[int, ...] | list[int]) -> float:
        return float(sum(self.demands[c] for c in route))

    def construct(self, method: str, rng: random.Random) -> CVRPSolution:
        if method in {"default", "greedy", "sequential"}:
            return greedy_sequential_constructor(self, rng)
        if method in {"random", "random_feasible"}:
            return random_feasible_constructor(self, rng)
        raise ValueError(f"Unknown CVRP constructor: {method}")

    def evaluate(self, solution: CVRPSolution) -> float:
        return self.evaluator.evaluate(solution)

    def is_feasible(self, solution: CVRPSolution) -> bool:
        visited = [c for route in solution.routes for c in route]
        expected = set(range(1, self.n_customers + 1))
        if set(visited) != expected or len(visited) != len(expected):
            return False
        return all(self.route_load(route) <= self.capacity for route in solution.routes)

    def iter_moves(self, solution: CVRPSolution, rng: random.Random) -> Iterable[CVRPMove]:
        for move in generate_moves(solution, rng=rng):
            candidate = self.apply_move(solution, move)
            if self.is_feasible(candidate):
                yield move

    def apply_move(self, solution: CVRPSolution, move: CVRPMove) -> CVRPSolution:
        routes = [list(route) for route in solution.routes]

        if isinstance(move, RelocateMove):
            customer = routes[move.from_route].pop(move.from_pos)
            routes[move.to_route].insert(move.to_pos, customer)
        elif isinstance(move, SwapMove):
            routes[move.route_a][move.pos_a], routes[move.route_b][move.pos_b] = (
                routes[move.route_b][move.pos_b],
                routes[move.route_a][move.pos_a],
            )
        elif isinstance(move, TwoOptIntraMove):
            route = routes[move.route]
            i, j = sorted((move.i, move.j))
            route[i : j + 1] = reversed(route[i : j + 1])
        else:
            raise TypeError(f"Unsupported CVRP move type: {type(move)!r}")

        normalized = tuple(tuple(route) for route in routes if route)
        return CVRPSolution(normalized)
