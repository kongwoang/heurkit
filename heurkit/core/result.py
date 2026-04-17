"""Search result object."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class SearchResult:
    """Structured output from any search algorithm."""

    algorithm_name: str
    problem_name: str
    best_solution: Any
    best_objective: float
    is_feasible: bool
    iterations: int
    runtime_seconds: float
    history: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return (
            f"SearchResult(algorithm={self.algorithm_name}, "
            f"problem={self.problem_name}, "
            f"objective={self.best_objective:.4f}, "
            f"feasible={self.is_feasible}, "
            f"iterations={self.iterations}, "
            f"runtime={self.runtime_seconds:.3f}s)"
        )
