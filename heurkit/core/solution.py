"""Core solution abstractions."""

from __future__ import annotations

from typing import Protocol, TypeVar


class Solution(Protocol):
    """Protocol for domain solutions."""

    def copy(self) -> "Solution":
        """Return a deep-enough copy for safe mutation in search."""


SolutionT = TypeVar("SolutionT", bound=Solution)
