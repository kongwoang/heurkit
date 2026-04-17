"""Generic hill climbing."""

from __future__ import annotations

import time

from heurkit.core.problem import Problem
from heurkit.core.random_state import make_random
from heurkit.core.runtime import SearchAlgorithm


class HillClimbing(SearchAlgorithm):
    """Best-improvement hill climbing on problem neighborhood."""

    algorithm_name = "hill_climb"

    def __init__(
        self,
        *,
        constructor: str = "default",
        neighborhood_sample: int | None = None,
        first_improvement: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(constructor=constructor, **kwargs)
        self.neighborhood_sample = neighborhood_sample
        self.first_improvement = first_improvement

    def solve(self, problem: Problem) -> SearchResult:
        rng = make_random(self.seed)
        start_time = time.perf_counter()
        state = self._init_state(problem, rng)

        while not self.stopping.should_stop(
            state.iteration,
            start_time,
            state.last_improvement_iteration,
        ):
            moves = list(problem.iter_moves(state.current_solution, rng))
            if not moves:
                break
            if self.neighborhood_sample is not None and len(moves) > self.neighborhood_sample:
                moves = rng.sample(moves, self.neighborhood_sample)

            best_candidate = state.current_solution
            best_candidate_obj = state.current_objective
            improved = False

            for move in moves:
                candidate = problem.apply_move(state.current_solution, move)
                if not problem.is_feasible(candidate):
                    continue
                obj = problem.evaluate(candidate)
                if obj < best_candidate_obj:
                    best_candidate = candidate
                    best_candidate_obj = obj
                    improved = True
                    if self.first_improvement:
                        break

            if improved:
                state.current_solution = best_candidate
                state.current_objective = best_candidate_obj
                self._update_best(state, best_candidate, best_candidate_obj)

            state.iteration += 1
            self._record_iteration(state)

            if not improved and self.stopping.no_improvement_iterations is None:
                break

        return self._finalize_result(
            problem,
            state,
            start_time,
            metadata={"constructor": self.constructor},
        )
