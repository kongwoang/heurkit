"""TSP solution representation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TSPSolution:
    """Tour permutation over all city indices."""

    tour: tuple[int, ...]

    def copy(self) -> "TSPSolution":
        return TSPSolution(tuple(self.tour))
