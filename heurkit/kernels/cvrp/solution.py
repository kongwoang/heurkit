"""CVRP solution representation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CVRPSolution:
    """Tuple of customer routes (depot is implicit at index 0)."""

    routes: tuple[tuple[int, ...], ...]

    def copy(self) -> "CVRPSolution":
        return CVRPSolution(tuple(tuple(route) for route in self.routes))
