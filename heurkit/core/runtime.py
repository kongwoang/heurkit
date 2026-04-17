"""Shared runtime scaffolding for all search algorithms."""

from __future__ import annotations

import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Generic, TypeVar

from heurkit.core.callbacks import ResultCallback, SearchCallback
from heurkit.core.problem import M, Problem, S
from heurkit.core.result import SearchResult
from heurkit.core.stopping import StoppingCriteria


@dataclass
class RuntimeState(Generic[S]):
    """Mutable state tracked during search."""

    current_solution: S
    current_objective: float
    best_solution: S
    best_objective: float
    iteration: int = 0
    last_improvement_iteration: int = 0
    history: list[float] = field(default_factory=list)


class SearchAlgorithm(ABC, Generic[S, M]):
    """Base class for all generic algorithms."""

    algorithm_name = "search"

    def __init__(
        self,
        *,
        constructor: str = "default",
        seed: int | None = None,
        stopping: StoppingCriteria | None = None,
        max_iterations: int | None = 200,
        time_limit: float | None = None,
        no_improvement_iterations: int | None = None,
        track_history: bool = True,
        on_iteration: SearchCallback | None = None,
        on_result: ResultCallback | None = None,
    ) -> None:
        self.constructor = constructor
        self.seed = seed
        self.stopping = stopping or StoppingCriteria(
            max_iterations=max_iterations,
            max_seconds=time_limit,
            no_improvement_iterations=no_improvement_iterations,
        )
        self.track_history = track_history
        self.on_iteration = on_iteration
        self.on_result = on_result

    @abstractmethod
    def solve(self, problem: Problem[S, M]) -> SearchResult:
        """Run search and return result."""

    def _init_state(self, problem: Problem[S, M], rng: random.Random) -> RuntimeState[S]:
        solution = problem.construct(self.constructor, rng)
        obj = problem.evaluate(solution)
        history = [obj] if self.track_history else []
        return RuntimeState(
            current_solution=solution,
            current_objective=obj,
            best_solution=solution,
            best_objective=obj,
            history=history,
        )

    def _update_best(self, state: RuntimeState[S], candidate: S, objective: float) -> None:
        if objective < state.best_objective:
            state.best_solution = candidate
            state.best_objective = objective
            state.last_improvement_iteration = state.iteration

    def _record_iteration(self, state: RuntimeState[S]) -> None:
        if self.track_history:
            state.history.append(state.best_objective)
        if self.on_iteration is not None:
            self.on_iteration(state.iteration, state.best_objective)

    def _finalize_result(
        self,
        problem: Problem[S, M],
        state: RuntimeState[S],
        start_time: float,
        metadata: dict[str, object] | None = None,
    ) -> SearchResult:
        result = SearchResult(
            algorithm_name=self.algorithm_name,
            problem_name=problem.name,
            best_solution=state.best_solution,
            best_objective=state.best_objective,
            is_feasible=problem.is_feasible(state.best_solution),
            iterations=state.iteration,
            runtime_seconds=time.perf_counter() - start_time,
            history=state.history,
            metadata=metadata or {},
        )
        if self.on_result is not None:
            self.on_result(result)
        return result
