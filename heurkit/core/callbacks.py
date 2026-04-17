"""Optional callback hooks for search runtime."""

from __future__ import annotations

from typing import Protocol

from heurkit.core.result import SearchResult


class SearchCallback(Protocol):
    """Hook called on each iteration."""

    def __call__(self, iteration: int, best_objective: float) -> None:
        """Receive iterative progress."""


class ResultCallback(Protocol):
    """Hook called when search completes."""

    def __call__(self, result: SearchResult) -> None:
        """Receive final search result."""
