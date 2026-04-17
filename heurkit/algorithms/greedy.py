"""Greedy constructor wrapper."""

from __future__ import annotations

import time

from heurkit.core.problem import Problem
from heurkit.core.random_state import make_random
from heurkit.core.result import SearchResult
from heurkit.core.runtime import SearchAlgorithm


class GreedySolver(SearchAlgorithm):
    """Run one constructor and return its solution."""

    algorithm_name = "greedy"

    def solve(self, problem: Problem):
        rng = make_random(self.seed)
        start = time.perf_counter()
        solution = problem.construct(self.constructor, rng)
        objective = problem.evaluate(solution)
        result = SearchResult(
            algorithm_name=self.algorithm_name,
            problem_name=problem.name,
            best_solution=solution,
            best_objective=objective,
            is_feasible=problem.is_feasible(solution),
            iterations=0,
            runtime_seconds=time.perf_counter() - start,
            history=[objective] if self.track_history else [],
            metadata={"constructor": self.constructor},
        )
        if self.on_result is not None:
            self.on_result(result)
        return result
