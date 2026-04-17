from __future__ import annotations

from heurkit.kernels.tsp.moves import SwapMove, TwoOptMove
from heurkit.kernels.tsp.problem import TSPProblem


def test_tsp_constructors_produce_valid_tours() -> None:
    problem = TSPProblem.random_instance(n_cities=12, seed=10)
    rng_seed = 123

    random_solution = problem.construct("random", __import__("random").Random(rng_seed))
    nn_solution = problem.construct("nearest_neighbor", __import__("random").Random(rng_seed))

    assert problem.is_feasible(random_solution)
    assert problem.is_feasible(nn_solution)


def test_tsp_evaluator_on_square() -> None:
    coords = [(0, 0), (1, 0), (1, 1), (0, 1)]
    problem = TSPProblem.from_coordinates(coords)
    solution = problem.construct("nearest_neighbor", __import__("random").Random(1))
    value = problem.evaluate(solution)
    assert value >= 4.0
    assert value <= 4.0 + 2**0.5


def test_tsp_moves_preserve_feasibility() -> None:
    problem = TSPProblem.random_instance(n_cities=10, seed=3)
    solution = problem.construct("random", __import__("random").Random(4))

    moved = problem.apply_move(solution, SwapMove(0, 1))
    moved2 = problem.apply_move(solution, TwoOptMove(2, 7))

    assert problem.is_feasible(moved)
    assert problem.is_feasible(moved2)
