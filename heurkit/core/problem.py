"""Generic problem abstraction shared by all kernels."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from typing import Generic, Hashable, Iterable, TypeVar

from heurkit.core.solution import Solution

S = TypeVar("S", bound=Solution)
M = TypeVar("M")


class Problem(ABC, Generic[S, M]):
    """Domain-specific kernel interface consumed by generic algorithms."""

    name: str

    @abstractmethod
    def construct(self, method: str, rng: random.Random) -> S:
        """Build an initial solution using a named constructor."""

    @abstractmethod
    def evaluate(self, solution: S) -> float:
        """Return objective value (lower is better)."""

    @abstractmethod
    def is_feasible(self, solution: S) -> bool:
        """Check domain feasibility."""

    @abstractmethod
    def iter_moves(self, solution: S, rng: random.Random) -> Iterable[M]:
        """Generate neighborhood moves for the solution."""

    @abstractmethod
    def apply_move(self, solution: S, move: M) -> S:
        """Apply move and return a new solution."""

    def move_signature(self, move: M) -> Hashable:
        """Stable key for tabu memory."""
        return repr(move)

    def objective_with_penalty(self, solution: S, penalty: float = 1e6) -> float:
        """Optional helper if a kernel wants hard penalties for infeasibility."""
        value = self.evaluate(solution)
        if not self.is_feasible(solution):
            value += penalty
        return value
