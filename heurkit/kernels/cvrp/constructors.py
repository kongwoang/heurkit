"""CVRP initial constructors."""

from __future__ import annotations

import random

from heurkit.kernels.cvrp.solution import CVRPSolution


def greedy_sequential_constructor(problem, rng: random.Random) -> CVRPSolution:
    """Build routes by repeatedly choosing nearest feasible customer."""
    remaining = set(range(1, problem.n_customers + 1))
    routes: list[list[int]] = []

    while remaining:
        route: list[int] = []
        load = 0.0
        current = 0

        while True:
            feasible = [c for c in remaining if load + problem.demands[c] <= problem.capacity]
            if not feasible:
                break
            nxt = min(feasible, key=lambda c: problem.distance_matrix[current, c])
            route.append(nxt)
            remaining.remove(nxt)
            load += problem.demands[nxt]
            current = nxt

        if not route:
            # Fallback: force assign one customer to avoid deadlock if capacity is invalid.
            forced = remaining.pop()
            route = [forced]

        routes.append(route)

    return CVRPSolution(tuple(tuple(route) for route in routes))


def random_feasible_constructor(problem, rng: random.Random) -> CVRPSolution:
    """Randomly assign customers into feasible routes."""
    customers = list(range(1, problem.n_customers + 1))
    rng.shuffle(customers)

    routes: list[list[int]] = []
    loads: list[float] = []

    for customer in customers:
        demand = problem.demands[customer]
        candidate_routes = [i for i, load in enumerate(loads) if load + demand <= problem.capacity]
        if candidate_routes:
            idx = rng.choice(candidate_routes)
            routes[idx].append(customer)
            loads[idx] += demand
        else:
            routes.append([customer])
            loads.append(demand)

    for route in routes:
        rng.shuffle(route)

    return CVRPSolution(tuple(tuple(route) for route in routes))
