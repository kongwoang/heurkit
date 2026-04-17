"""Benchmark-style demo across all kernels."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from heurkit.algorithms.greedy import GreedySolver
from heurkit.algorithms.hill_climb import HillClimbing
from heurkit.algorithms.iterated_local_search import IteratedLocalSearch
from heurkit.algorithms.simulated_annealing import SimulatedAnnealing
from heurkit.algorithms.tabu import TabuSearch
from heurkit.core.result import SearchResult
from heurkit.kernels.binpacking.problem import BinPackingProblem
from heurkit.kernels.cvrp.problem import CVRPProblem
from heurkit.kernels.tsp.problem import TSPProblem
from heurkit.utils.metrics import format_table, summarize_results
from heurkit.utils.plotting import plot_histories



def run_tsp(seed: int = 42) -> list[SearchResult]:
    problem = TSPProblem.random_instance(n_cities=45, seed=seed)
    solvers = [
        GreedySolver(constructor="nearest_neighbor", time_limit=2.0, seed=seed),
        HillClimbing(
            constructor="nearest_neighbor",
            max_iterations=260,
            time_limit=2.0,
            seed=seed,
            neighborhood_sample=250,
        ),
        SimulatedAnnealing(
            constructor="nearest_neighbor",
            max_iterations=700,
            time_limit=2.0,
            seed=seed,
            initial_temperature=8.0,
        ),
        TabuSearch(
            constructor="nearest_neighbor",
            max_iterations=260,
            time_limit=2.0,
            seed=seed,
            tabu_tenure=25,
        ),
    ]
    return [solver.solve(problem) for solver in solvers]


def run_cvrp(seed: int = 42) -> list[SearchResult]:
    problem = CVRPProblem.random_instance(n_customers=24, seed=seed, capacity=30)
    solvers = [
        GreedySolver(constructor="greedy", time_limit=2.0, seed=seed),
        HillClimbing(
            constructor="greedy",
            max_iterations=180,
            time_limit=2.0,
            seed=seed,
            neighborhood_sample=140,
        ),
        SimulatedAnnealing(
            constructor="random_feasible",
            max_iterations=500,
            time_limit=2.0,
            seed=seed,
            initial_temperature=6.0,
        ),
        TabuSearch(
            constructor="greedy",
            max_iterations=220,
            time_limit=2.0,
            seed=seed,
            tabu_tenure=20,
            neighborhood_sample=180,
        ),
    ]
    return [solver.solve(problem) for solver in solvers]


def run_binpacking(seed: int = 42) -> list[SearchResult]:
    problem = BinPackingProblem.random_instance(n_items=75, seed=seed, capacity=10)
    solvers = [
        GreedySolver(constructor="first_fit_decreasing", time_limit=2.0, seed=seed),
        HillClimbing(
            constructor="first_fit_decreasing",
            max_iterations=160,
            time_limit=2.0,
            seed=seed,
            neighborhood_sample=140,
        ),
        IteratedLocalSearch(
            constructor="first_fit_decreasing",
            max_iterations=170,
            time_limit=2.0,
            seed=seed,
            perturbation_strength=2,
        ),
        SimulatedAnnealing(
            constructor="random_feasible",
            max_iterations=450,
            time_limit=2.0,
            seed=seed,
            initial_temperature=5.0,
        ),
    ]
    return [solver.solve(problem) for solver in solvers]


def main() -> None:
    all_results: list[SearchResult] = []

    for runner in (run_tsp, run_cvrp, run_binpacking):
        results = runner()
        all_results.extend(results)
        rows = summarize_results(results)
        print(f"\n=== {results[0].problem_name} ===")
        print(format_table(rows))

        plot_path = Path("artifacts") / f"{results[0].problem_name.lower()}_history.png"
        saved = plot_histories(results, plot_path)
        print(f"Saved progress plot: {saved}")


if __name__ == "__main__":
    main()
