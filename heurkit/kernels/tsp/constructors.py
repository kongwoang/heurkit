"""TSP initial solution constructors."""

from __future__ import annotations

import random

import numpy as np

from heurkit.kernels.tsp.solution import TSPSolution


def random_constructor(n: int, rng: random.Random) -> TSPSolution:
    """Random permutation constructor."""
    tour = list(range(n))
    rng.shuffle(tour)
    return TSPSolution(tuple(tour))


def nearest_neighbor_constructor(
    distance_matrix: np.ndarray,
    rng: random.Random,
    start_city: int | None = None,
) -> TSPSolution:
    """Nearest-neighbor greedy constructor."""
    n = distance_matrix.shape[0]
    current = start_city if start_city is not None else rng.randrange(n)
    unvisited = set(range(n))
    unvisited.remove(current)
    tour = [current]

    while unvisited:
        nxt = min(unvisited, key=lambda city: distance_matrix[current, city])
        unvisited.remove(nxt)
        tour.append(nxt)
        current = nxt

    return TSPSolution(tuple(tour))
