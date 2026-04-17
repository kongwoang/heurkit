"""Distance-related helpers."""

from __future__ import annotations

import numpy as np


def euclidean_distance_matrix(coords: np.ndarray) -> np.ndarray:
    """Compute full Euclidean distance matrix for 2D points."""
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt((diff**2).sum(axis=2))


def cycle_distance(distance_matrix: np.ndarray, tour: tuple[int, ...]) -> float:
    """Distance of closed tour."""
    n = len(tour)
    return float(sum(distance_matrix[tour[i], tour[(i + 1) % n]] for i in range(n)))


def route_distance(distance_matrix: np.ndarray, route: tuple[int, ...], depot: int = 0) -> float:
    """Distance of open route returning to depot."""
    if not route:
        return 0.0
    total = float(distance_matrix[depot, route[0]])
    total += float(sum(distance_matrix[route[i], route[i + 1]] for i in range(len(route) - 1)))
    total += float(distance_matrix[route[-1], depot])
    return total
