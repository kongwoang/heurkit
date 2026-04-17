"""Bin packing constructors."""

from __future__ import annotations

import random

from heurkit.kernels.binpacking.solution import BinPackingSolution


def _first_fit_from_order(problem, order: list[int]) -> BinPackingSolution:
    bins: list[list[int]] = []
    loads: list[int] = []
    for item in order:
        size = problem.item_sizes[item]
        placed = False
        for idx in range(len(bins)):
            if loads[idx] + size <= problem.capacity:
                bins[idx].append(item)
                loads[idx] += size
                placed = True
                break
        if not placed:
            bins.append([item])
            loads.append(size)
    return BinPackingSolution(tuple(tuple(b) for b in bins))


def first_fit_constructor(problem, _: random.Random) -> BinPackingSolution:
    """First-fit using natural item order."""
    order = list(range(problem.n_items))
    return _first_fit_from_order(problem, order)


def first_fit_decreasing_constructor(problem, _: random.Random) -> BinPackingSolution:
    """First-fit decreasing by item size."""
    order = sorted(range(problem.n_items), key=lambda i: problem.item_sizes[i], reverse=True)
    return _first_fit_from_order(problem, order)


def random_feasible_constructor(problem, rng: random.Random) -> BinPackingSolution:
    """Randomized first-fit over shuffled items."""
    order = list(range(problem.n_items))
    rng.shuffle(order)
    return _first_fit_from_order(problem, order)
