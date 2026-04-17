"""Bin packing solution representation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BinPackingSolution:
    """Tuple of bins, each bin is a tuple of item indices."""

    bins: tuple[tuple[int, ...], ...]

    def copy(self) -> "BinPackingSolution":
        return BinPackingSolution(tuple(tuple(b) for b in self.bins))
