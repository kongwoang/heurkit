"""Bin packing evaluator."""

from __future__ import annotations

from heurkit.kernels.binpacking.solution import BinPackingSolution


class BinPackingEvaluator:
    """Objective: minimize bin count, then load imbalance."""

    def __init__(self, item_sizes: tuple[int, ...], capacity: int) -> None:
        self.item_sizes = item_sizes
        self.capacity = capacity

    def evaluate(self, solution: BinPackingSolution) -> float:
        loads = [sum(self.item_sizes[i] for i in b) for b in solution.bins]
        if not loads:
            return 0.0
        mean = sum(loads) / len(loads)
        imbalance = sum((l - mean) ** 2 for l in loads) / len(loads)
        return float(len(solution.bins) + 1e-4 * imbalance)
