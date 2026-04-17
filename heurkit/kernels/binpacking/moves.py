"""Bin packing move operators."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MoveItemMove:
    from_bin: int
    item_pos: int
    to_bin: int


@dataclass(frozen=True, slots=True)
class SwapItemsMove:
    bin_a: int
    pos_a: int
    bin_b: int
    pos_b: int
