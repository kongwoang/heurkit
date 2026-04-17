from __future__ import annotations

from heurkit.kernels.binpacking.moves import MoveItemMove
from heurkit.kernels.binpacking.problem import BinPackingProblem


def test_binpacking_constructors_feasible() -> None:
    problem = BinPackingProblem(item_sizes=(4, 3, 2, 5, 1, 4), capacity=6)
    ff = problem.construct("first_fit", __import__("random").Random(1))
    ffd = problem.construct("first_fit_decreasing", __import__("random").Random(1))

    assert problem.is_feasible(ff)
    assert problem.is_feasible(ffd)
    assert len(ffd.bins) <= len(ff.bins)


def test_binpacking_move_preserves_item_set() -> None:
    problem = BinPackingProblem(item_sizes=(5, 4, 3, 2, 1), capacity=7)
    solution = problem.construct("first_fit", __import__("random").Random(1))

    if len(solution.bins) > 1 and solution.bins[0]:
        moved = problem.apply_move(solution, MoveItemMove(0, 0, 1))
        assert set(i for b in moved.bins for i in b) == set(range(problem.n_items))
