"""Default algorithm presets by problem type."""

from __future__ import annotations

from heurkit.algorithms.greedy import GreedySolver
from heurkit.algorithms.hill_climb import HillClimbing
from heurkit.algorithms.iterated_local_search import IteratedLocalSearch
from heurkit.algorithms.simulated_annealing import SimulatedAnnealing
from heurkit.algorithms.tabu import TabuSearch



def build_presets(problem_name: str, time_limit: float, seed: int | None):
    """Return a small preset portfolio for the given problem."""
    pname = problem_name.lower()

    if "tsp" in pname:
        return [
            GreedySolver(constructor="nearest_neighbor", time_limit=time_limit, seed=seed),
            HillClimbing(
                constructor="nearest_neighbor",
                max_iterations=200,
                time_limit=time_limit,
                seed=seed,
                neighborhood_sample=200,
            ),
            SimulatedAnnealing(
                constructor="nearest_neighbor",
                max_iterations=600,
                time_limit=time_limit,
                seed=seed,
                initial_temperature=8.0,
            ),
        ]

    if "cvrp" in pname:
        return [
            GreedySolver(constructor="greedy", time_limit=time_limit, seed=seed),
            TabuSearch(
                constructor="greedy",
                max_iterations=220,
                time_limit=time_limit,
                seed=seed,
                tabu_tenure=20,
                neighborhood_sample=180,
            ),
            SimulatedAnnealing(
                constructor="random_feasible",
                max_iterations=500,
                time_limit=time_limit,
                seed=seed,
                initial_temperature=6.0,
            ),
        ]

    if "bin" in pname:
        return [
            GreedySolver(constructor="first_fit_decreasing", time_limit=time_limit, seed=seed),
            HillClimbing(
                constructor="first_fit_decreasing",
                max_iterations=150,
                time_limit=time_limit,
                seed=seed,
                neighborhood_sample=140,
            ),
            IteratedLocalSearch(
                constructor="first_fit_decreasing",
                max_iterations=160,
                time_limit=time_limit,
                seed=seed,
                perturbation_strength=2,
            ),
        ]

    return [
        GreedySolver(constructor="default", time_limit=time_limit, seed=seed),
        HillClimbing(
            constructor="default",
            max_iterations=150,
            time_limit=time_limit,
            seed=seed,
            neighborhood_sample=120,
        ),
    ]
