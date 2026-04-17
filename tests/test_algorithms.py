from __future__ import annotations

from heurkit.algorithms.greedy import GreedySolver
from heurkit.algorithms.hill_climb import HillClimbing
from heurkit.algorithms.iterated_local_search import IteratedLocalSearch
from heurkit.algorithms.simulated_annealing import SimulatedAnnealing
from heurkit.algorithms.tabu import TabuSearch
from heurkit.kernels.binpacking.problem import BinPackingProblem
from heurkit.kernels.cvrp.problem import CVRPProblem
from heurkit.kernels.tsp.problem import TSPProblem
from heurkit.portfolio.auto import AutoSolver


def test_algorithms_run_on_tsp() -> None:
    problem = TSPProblem.random_instance(n_cities=20, seed=12)
    greedy = GreedySolver(constructor="nearest_neighbor", seed=12)
    hill = HillClimbing(constructor="nearest_neighbor", max_iterations=30, seed=12)
    sa = SimulatedAnnealing(constructor="nearest_neighbor", max_iterations=80, seed=12)

    r0 = greedy.solve(problem)
    r1 = hill.solve(problem)
    r2 = sa.solve(problem)

    assert r0.is_feasible and r1.is_feasible and r2.is_feasible
    assert r1.best_objective <= r0.best_objective + 1e-9


def test_algorithms_run_on_cvrp() -> None:
    problem = CVRPProblem.random_instance(n_customers=14, seed=9, capacity=20)
    tabu = TabuSearch(constructor="greedy", max_iterations=40, seed=9)
    sa = SimulatedAnnealing(constructor="random_feasible", max_iterations=80, seed=9)

    r1 = tabu.solve(problem)
    r2 = sa.solve(problem)

    assert r1.is_feasible
    assert r2.is_feasible


def test_algorithms_run_on_binpacking() -> None:
    problem = BinPackingProblem.random_instance(n_items=35, seed=9, capacity=10)
    hill = HillClimbing(constructor="first_fit_decreasing", max_iterations=40, seed=9)
    ils = IteratedLocalSearch(constructor="first_fit_decreasing", max_iterations=40, seed=9)

    r1 = hill.solve(problem)
    r2 = ils.solve(problem)

    assert r1.is_feasible
    assert r2.is_feasible


def test_autosolver_all_domains() -> None:
    auto = AutoSolver(time_limit=1.0, seed=42)

    tsp_result = auto.solve(TSPProblem.random_instance(n_cities=18, seed=1))
    cvrp_result = auto.solve(CVRPProblem.random_instance(n_customers=12, seed=2, capacity=20))
    bp_result = auto.solve(BinPackingProblem.random_instance(n_items=28, seed=3, capacity=10))

    assert tsp_result.is_feasible
    assert cvrp_result.is_feasible
    assert bp_result.is_feasible
