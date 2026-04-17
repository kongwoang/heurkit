"""Evaluator protocol."""

from __future__ import annotations

from typing import Generic, Protocol, TypeVar

from heurkit.core.solution import Solution

S = TypeVar("S", bound=Solution)


class Evaluator(Protocol, Generic[S]):
    """Evaluate a solution objective (lower is better)."""

    def evaluate(self, solution: S) -> float:
        """Return objective value."""
