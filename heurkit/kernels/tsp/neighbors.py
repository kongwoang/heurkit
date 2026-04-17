"""TSP neighborhood generators."""

from __future__ import annotations

import random
from collections.abc import Iterable

from heurkit.kernels.tsp.moves import InsertMove, SwapMove, TwoOptMove


def _swap_moves(n: int) -> list[SwapMove]:
    return [SwapMove(i, j) for i in range(n - 1) for j in range(i + 1, n)]


def _two_opt_moves(n: int) -> list[TwoOptMove]:
    return [TwoOptMove(i, j) for i in range(n - 1) for j in range(i + 1, n)]


def _insert_moves(n: int) -> list[InsertMove]:
    return [InsertMove(i, j) for i in range(n) for j in range(n) if i != j]


def generate_moves(
    n: int,
    *,
    move_types: tuple[str, ...] = ("swap", "two_opt", "insert"),
    rng: random.Random | None = None,
) -> Iterable[SwapMove | TwoOptMove | InsertMove]:
    """Generate mixed TSP neighborhood moves."""
    moves: list[SwapMove | TwoOptMove | InsertMove] = []
    for move_type in move_types:
        if move_type == "swap":
            moves.extend(_swap_moves(n))
        elif move_type == "two_opt":
            moves.extend(_two_opt_moves(n))
        elif move_type == "insert":
            moves.extend(_insert_moves(n))
        else:
            raise ValueError(f"Unknown TSP move type: {move_type}")

    if rng is not None:
        rng.shuffle(moves)
    return moves
