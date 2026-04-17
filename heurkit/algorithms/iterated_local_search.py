"""Generic Iterated Local Search (ILS)."""

from __future__ import annotations

import time

from heurkit.core.problem import Problem
from heurkit.core.random_state import make_random
from heurkit.core.runtime import SearchAlgorithm


class IteratedLocalSearch(SearchAlgorithm):
    """Perturb + local improvement loop."""

    algorithm_name = "iterated_local_search"

    def __init__(
        self,
        *,
        constructor: str = "default",
        local_steps: int = 25,
        perturbation_strength: int = 2,
        neighborhood_sample: int | None = 120,
        **kwargs,
    ) -> None:
        super().__init__(constructor=constructor, **kwargs)
        self.local_steps = local_steps
        self.perturbation_strength = perturbation_strength
        self.neighborhood_sample = neighborhood_sample

    def _local_improve(self, problem: Problem, rng, solution, objective):
        current_solution = solution
        current_obj = objective
        for _ in range(self.local_steps):
            moves = list(problem.iter_moves(current_solution, rng))
            if not moves:
                break
            if self.neighborhood_sample is not None and len(moves) > self.neighborhood_sample:
                moves = rng.sample(moves, self.neighborhood_sample)

            best_sol = current_solution
            best_obj = current_obj
            for move in moves:
                candidate = problem.apply_move(current_solution, move)
                if not problem.is_feasible(candidate):
                    continue
                obj = problem.evaluate(candidate)
                if obj < best_obj:
                    best_sol = candidate
                    best_obj = obj

            if best_obj < current_obj:
                current_solution = best_sol
                current_obj = best_obj
            else:
                break
        return current_solution, current_obj

    def _perturb(self, problem: Problem, rng, solution):
        perturbed = solution
        for _ in range(self.perturbation_strength):
            moves = list(problem.iter_moves(perturbed, rng))
            if not moves:
                break
            move = rng.choice(moves)
            candidate = problem.apply_move(perturbed, move)
            if problem.is_feasible(candidate):
                perturbed = candidate
        return perturbed

    def solve(self, problem: Problem) -> SearchResult:
        rng = make_random(self.seed)
        start_time = time.perf_counter()
        state = self._init_state(problem, rng)

        local_sol, local_obj = self._local_improve(
            problem,
            rng,
            state.current_solution,
            state.current_objective,
        )
        state.current_solution = local_sol
        state.current_objective = local_obj
        self._update_best(state, local_sol, local_obj)

        while not self.stopping.should_stop(
            state.iteration,
            start_time,
            state.last_improvement_iteration,
        ):
            perturbed = self._perturb(problem, rng, state.current_solution)
            perturbed_obj = problem.evaluate(perturbed)
            candidate, candidate_obj = self._local_improve(problem, rng, perturbed, perturbed_obj)

            if candidate_obj < state.current_objective or rng.random() < 0.05:
                state.current_solution = candidate
                state.current_objective = candidate_obj

            self._update_best(state, candidate, candidate_obj)
            state.iteration += 1
            self._record_iteration(state)

        return self._finalize_result(
            problem,
            state,
            start_time,
            metadata={
                "constructor": self.constructor,
                "local_steps": self.local_steps,
                "perturbation_strength": self.perturbation_strength,
            },
        )
