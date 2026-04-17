"""Generic tabu search."""

from __future__ import annotations

import time
from collections import deque

from heurkit.core.problem import Problem
from heurkit.core.random_state import make_random
from heurkit.core.runtime import SearchAlgorithm


class TabuSearch(SearchAlgorithm):
    """Tabu search with fixed tenure and aspiration by best-so-far."""

    algorithm_name = "tabu"

    def __init__(
        self,
        *,
        constructor: str = "default",
        tabu_tenure: int = 20,
        neighborhood_sample: int | None = 150,
        **kwargs,
    ) -> None:
        super().__init__(constructor=constructor, **kwargs)
        self.tabu_tenure = tabu_tenure
        self.neighborhood_sample = neighborhood_sample

    def solve(self, problem: Problem) -> SearchResult:
        rng = make_random(self.seed)
        start_time = time.perf_counter()
        state = self._init_state(problem, rng)
        tabu = deque(maxlen=max(1, self.tabu_tenure))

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

            best_move = None
            best_candidate = None
            best_obj = float("inf")

            for move in moves:
                candidate = problem.apply_move(state.current_solution, move)
                if not problem.is_feasible(candidate):
                    continue
                obj = problem.evaluate(candidate)
                signature = problem.move_signature(move)
                is_tabu = signature in tabu
                if is_tabu and obj >= state.best_objective:
                    continue
                if obj < best_obj:
                    best_obj = obj
                    best_candidate = candidate
                    best_move = move

            if best_candidate is None or best_move is None:
                break

            state.current_solution = best_candidate
            state.current_objective = best_obj
            tabu.append(problem.move_signature(best_move))
            self._update_best(state, best_candidate, best_obj)

            state.iteration += 1
            self._record_iteration(state)

        return self._finalize_result(
            problem,
            state,
            start_time,
            metadata={
                "constructor": self.constructor,
                "tabu_tenure": self.tabu_tenure,
            },
        )
