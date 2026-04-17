"""TSP move operators."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SwapMove:
    i: int
    j: int


@dataclass(frozen=True, slots=True)
class TwoOptMove:
    i: int
    j: int


@dataclass(frozen=True, slots=True)
class InsertMove:
    i: int
    j: int
