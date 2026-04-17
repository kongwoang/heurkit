"""CVRP neighborhood generators."""

from __future__ import annotations

import random
from collections.abc import Iterable

from heurkit.kernels.cvrp.moves import RelocateMove, SwapMove, TwoOptIntraMove
from heurkit.kernels.cvrp.solution import CVRPSolution

CVRPMove = RelocateMove | SwapMove | TwoOptIntraMove


def _relocate_moves(solution: CVRPSolution) -> list[RelocateMove]:
    moves: list[RelocateMove] = []
    routes = solution.routes
    for r_idx, route in enumerate(routes):
        for pos in range(len(route)):
            for to_idx, to_route in enumerate(routes):
                for to_pos in range(len(to_route) + 1):
                    if r_idx == to_idx and (to_pos == pos or to_pos == pos + 1):
                        continue
                    moves.append(RelocateMove(r_idx, pos, to_idx, to_pos))
    return moves


def _swap_moves(solution: CVRPSolution) -> list[SwapMove]:
    moves: list[SwapMove] = []
    routes = solution.routes
    for i in range(len(routes)):
        for j in range(i + 1, len(routes)):
            for pi in range(len(routes[i])):
                for pj in range(len(routes[j])):
                    moves.append(SwapMove(i, pi, j, pj))
    return moves


def _two_opt_moves(solution: CVRPSolution) -> list[TwoOptIntraMove]:
    moves: list[TwoOptIntraMove] = []
    for r_idx, route in enumerate(solution.routes):
        if len(route) < 4:
            continue
        for i in range(len(route) - 1):
            for j in range(i + 1, len(route)):
                moves.append(TwoOptIntraMove(r_idx, i, j))
    return moves


def generate_moves(
    solution: CVRPSolution,
    *,
    move_types: tuple[str, ...] = ("relocate", "swap", "two_opt"),
    rng: random.Random | None = None,
) -> Iterable[CVRPMove]:
    """Generate mixed CVRP moves."""
    moves: list[CVRPMove] = []
    for move_type in move_types:
        if move_type == "relocate":
            moves.extend(_relocate_moves(solution))
        elif move_type == "swap":
            moves.extend(_swap_moves(solution))
        elif move_type == "two_opt":
            moves.extend(_two_opt_moves(solution))
        else:
            raise ValueError(f"Unknown CVRP move type: {move_type}")

    if rng is not None:
        rng.shuffle(moves)
    return moves
