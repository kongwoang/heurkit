"""Core move abstractions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class Move(Protocol):
    """Marker protocol for domain moves."""


@dataclass(frozen=True)
class NullMove:
    """Fallback move used when a neighborhood is empty."""

    reason: str = "no-move"
