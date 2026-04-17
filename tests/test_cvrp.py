from __future__ import annotations

from heurkit.kernels.cvrp.moves import RelocateMove
from heurkit.kernels.cvrp.problem import CVRPProblem


def _small_problem() -> CVRPProblem:
    depot = (0.0, 0.0)
    customers = [(1.0, 0.0), (2.0, 0.0), (0.0, 1.0), (0.0, 2.0)]
    demands = [2, 2, 1, 1]
    return CVRPProblem.from_data(depot, customers, demands, capacity=4)


def test_cvrp_constructors_feasible() -> None:
    problem = _small_problem()
    rnd = __import__("random").Random(1)

    greedy = problem.construct("greedy", rnd)
    random_feasible = problem.construct("random_feasible", __import__("random").Random(2))

    assert problem.is_feasible(greedy)
    assert problem.is_feasible(random_feasible)


def test_cvrp_relocate_move_keeps_customers() -> None:
    problem = _small_problem()
    solution = problem.construct("greedy", __import__("random").Random(3))

    if len(solution.routes) > 1 and solution.routes[0]:
        moved = problem.apply_move(solution, RelocateMove(0, 0, 1, len(solution.routes[1])))
        assert set(c for r in moved.routes for c in r) == {1, 2, 3, 4}
