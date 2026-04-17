"""Random helpers."""

from __future__ import annotations

import random

import numpy as np


def make_random(seed: int | None = None) -> random.Random:
    """Return a stdlib RNG with optional seed."""
    return random.Random(seed)


def make_numpy_rng(seed: int | None = None) -> np.random.Generator:
    """Return a NumPy RNG with optional seed."""
    return np.random.default_rng(seed)
