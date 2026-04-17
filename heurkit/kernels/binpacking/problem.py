"""Bin packing kernel implementation."""

from __future__ import annotations

import random
from collections.abc import Iterable
from dataclasses import dataclass

from heurkit.core.problem import Problem
from heurkit.core.random_state import make_numpy_rng
from heurkit.kernels.binpacking.constructors import (
    first_fit_constructor,
    first_fit_decreasing_constructor,
    random_feasible_constructor,
)
from heurkit.kernels.binpacking.evaluator import BinPackingEvaluator
from heurkit.kernels.binpacking.moves import MoveItemMove, SwapItemsMove
from heurkit.kernels.binpacking.neighbors import BinMove, generate_moves
from heurkit.kernels.binpacking.solution import BinPackingSolution


@dataclass(slots=True)
class BinPackingProblem(Problem[BinPackingSolution, BinMove]):
    """1D bin packing with item index assignment to bins."""

    item_sizes: tuple[int, ...]
    capacity: int
    name: str = "BinPacking"

    def __post_init__(self) -> None:
        if self.capacity <= 0:
            raise ValueError("capacity must be positive")
        if any(size <= 0 for size in self.item_sizes):
            raise ValueError("item sizes must be positive")
        if any(size > self.capacity for size in self.item_sizes):
            raise ValueError("all items must fit a bin")
        self.evaluator = BinPackingEvaluator(self.item_sizes, self.capacity)

    @classmethod
    def random_instance(
        cls,
        n_items: int = 50,
        seed: int | None = None,
        capacity: int = 10,
        size_low: int = 1,
        size_high: int = 9,
    ) -> "BinPackingProblem":
        rng = make_numpy_rng(seed)
        sizes = rng.integers(size_low, size_high + 1, size=n_items)
        sizes = [min(int(s), capacity) for s in sizes]
        return cls(item_sizes=tuple(sizes), capacity=capacity)

    @property
    def n_items(self) -> int:
        return len(self.item_sizes)

    def bin_load(self, items: tuple[int, ...] | list[int]) -> int:
        return int(sum(self.item_sizes[i] for i in items))

    def construct(self, method: str, rng: random.Random) -> BinPackingSolution:
        if method in {"default", "first_fit_decreasing", "ffd"}:
            return first_fit_decreasing_constructor(self, rng)
        if method in {"first_fit", "ff"}:
            return first_fit_constructor(self, rng)
        if method in {"random", "random_feasible"}:
            return random_feasible_constructor(self, rng)
        raise ValueError(f"Unknown BinPacking constructor: {method}")

    def evaluate(self, solution: BinPackingSolution) -> float:
        return self.evaluator.evaluate(solution)

    def is_feasible(self, solution: BinPackingSolution) -> bool:
        items = [i for b in solution.bins for i in b]
        if set(items) != set(range(self.n_items)) or len(items) != self.n_items:
            return False
        return all(self.bin_load(bin_items) <= self.capacity for bin_items in solution.bins)

    def iter_moves(self, solution: BinPackingSolution, rng: random.Random) -> Iterable[BinMove]:
        for move in generate_moves(solution, rng=rng):
            candidate = self.apply_move(solution, move)
            if self.is_feasible(candidate):
                yield move

    def apply_move(self, solution: BinPackingSolution, move: BinMove) -> BinPackingSolution:
        bins = [list(b) for b in solution.bins]

        if isinstance(move, MoveItemMove):
            item = bins[move.from_bin].pop(move.item_pos)
            bins[move.to_bin].append(item)
        elif isinstance(move, SwapItemsMove):
            bins[move.bin_a][move.pos_a], bins[move.bin_b][move.pos_b] = (
                bins[move.bin_b][move.pos_b],
                bins[move.bin_a][move.pos_a],
            )
        else:
            raise TypeError(f"Unsupported BinPacking move type: {type(move)!r}")

        normalized = tuple(tuple(b) for b in bins if b)
        return BinPackingSolution(normalized)
