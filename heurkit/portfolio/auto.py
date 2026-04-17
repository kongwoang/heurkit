"""Simple AutoSolver facade."""

from __future__ import annotations

from dataclasses import dataclass

from heurkit.core.problem import Problem
from heurkit.core.result import SearchResult
from heurkit.portfolio.presets import build_presets


@dataclass(slots=True)
class AutoSolver:
    """Run a small preset portfolio and return the best result."""

    time_limit: float = 2.0
    seed: int | None = None

    def solve(self, problem: Problem) -> SearchResult:
        candidates = build_presets(problem.name, self.time_limit, self.seed)
        results = [solver.solve(problem) for solver in candidates]
        return min(results, key=lambda r: r.best_objective)
