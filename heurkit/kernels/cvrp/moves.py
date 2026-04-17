"""CVRP move operators."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RelocateMove:
    from_route: int
    from_pos: int
    to_route: int
    to_pos: int


@dataclass(frozen=True, slots=True)
class SwapMove:
    route_a: int
    pos_a: int
    route_b: int
    pos_b: int


@dataclass(frozen=True, slots=True)
class TwoOptIntraMove:
    route: int
    i: int
    j: int
