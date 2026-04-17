from __future__ import annotations

import time

from heurkit.algorithms.hill_climb import HillClimbing
from heurkit.core.stopping import StoppingCriteria
from heurkit.kernels.tsp.problem import TSPProblem


def test_stopping_criteria_max_iterations() -> None:
    stop = StoppingCriteria(max_iterations=3)
    assert not stop.should_stop(iteration=2, start_time=time.perf_counter(), last_improvement_iteration=0)
    assert stop.should_stop(iteration=3, start_time=time.perf_counter(), last_improvement_iteration=0)


def test_search_result_fields_populated() -> None:
    problem = TSPProblem.random_instance(n_cities=15, seed=5)
    solver = HillClimbing(
        constructor="nearest_neighbor",
        max_iterations=20,
        time_limit=1.0,
        seed=5,
    )
    result = solver.solve(problem)

    assert result.algorithm_name == "hill_climb"
    assert result.problem_name == "TSP"
    assert result.iterations >= 0
    assert result.runtime_seconds >= 0.0
    assert isinstance(result.history, list)
    assert problem.is_feasible(result.best_solution)
