"""Generic simulated annealing."""

from __future__ import annotations

import math
import time

from heurkit.core.problem import Problem
from heurkit.core.random_state import make_random
from heurkit.core.runtime import SearchAlgorithm


class SimulatedAnnealing(SearchAlgorithm):
    """Neighborhood-based simulated annealing for minimization."""

    algorithm_name = "simulated_annealing"

    def __init__(
        self,
        *,
        constructor: str = "default",
        initial_temperature: float = 5.0,
        cooling_rate: float = 0.995,
        minimum_temperature: float = 1e-3,
        neighborhood_sample: int | None = 100,
        **kwargs,
    ) -> None:
        super().__init__(constructor=constructor, **kwargs)
        self.initial_temperature = initial_temperature
        self.cooling_rate = cooling_rate
        self.minimum_temperature = minimum_temperature
        self.neighborhood_sample = neighborhood_sample

    def solve(self, problem: Problem) -> SearchResult:
        rng = make_random(self.seed)
        start_time = time.perf_counter()
        state = self._init_state(problem, rng)
        temperature = self.initial_temperature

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

            move = rng.choice(moves)
            candidate = problem.apply_move(state.current_solution, move)
            if problem.is_feasible(candidate):
                obj = problem.evaluate(candidate)
                delta = obj - state.current_objective
                accept = delta <= 0
                if not accept and temperature > 0:
                    accept = rng.random() < math.exp(-delta / temperature)

                if accept:
                    state.current_solution = candidate
                    state.current_objective = obj
                    self._update_best(state, candidate, obj)

            state.iteration += 1
            self._record_iteration(state)
            temperature = max(self.minimum_temperature, temperature * self.cooling_rate)

        return self._finalize_result(
            problem,
            state,
            start_time,
            metadata={
                "constructor": self.constructor,
                "initial_temperature": self.initial_temperature,
                "cooling_rate": self.cooling_rate,
            },
        )
