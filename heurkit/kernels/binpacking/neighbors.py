"""Bin packing neighborhood generators."""

from __future__ import annotations

import random
from collections.abc import Iterable

from heurkit.kernels.binpacking.moves import MoveItemMove, SwapItemsMove
from heurkit.kernels.binpacking.solution import BinPackingSolution

BinMove = MoveItemMove | SwapItemsMove


def _move_item_moves(solution: BinPackingSolution) -> list[MoveItemMove]:
    moves: list[MoveItemMove] = []
    for i, bin_i in enumerate(solution.bins):
        for pos in range(len(bin_i)):
            for j in range(len(solution.bins)):
                if i == j:
                    continue
                moves.append(MoveItemMove(from_bin=i, item_pos=pos, to_bin=j))
    return moves


def _swap_item_moves(solution: BinPackingSolution) -> list[SwapItemsMove]:
    moves: list[SwapItemsMove] = []
    for i in range(len(solution.bins)):
        for j in range(i + 1, len(solution.bins)):
            for pi in range(len(solution.bins[i])):
                for pj in range(len(solution.bins[j])):
                    moves.append(SwapItemsMove(i, pi, j, pj))
    return moves


def generate_moves(
    solution: BinPackingSolution,
    *,
    move_types: tuple[str, ...] = ("move", "swap"),
    rng: random.Random | None = None,
) -> Iterable[BinMove]:
    """Generate mixed bin packing neighborhood moves."""
    moves: list[BinMove] = []
    for move_type in move_types:
        if move_type == "move":
            moves.extend(_move_item_moves(solution))
        elif move_type == "swap":
            moves.extend(_swap_item_moves(solution))
        else:
            raise ValueError(f"Unknown bin packing move type: {move_type}")

    if rng is not None:
        rng.shuffle(moves)
    return moves
