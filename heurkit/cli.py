"""Optional CLI for quick demos."""

from __future__ import annotations

import typer

from heurkit.algorithms.hill_climb import HillClimbing
from heurkit.kernels.binpacking.problem import BinPackingProblem
from heurkit.kernels.cvrp.problem import CVRPProblem
from heurkit.kernels.tsp.problem import TSPProblem
from heurkit.portfolio.auto import AutoSolver

app = typer.Typer(help="heurkit demo CLI")


@app.command()
def tsp(seed: int = 42, n_cities: int = 35, time_limit: float = 2.0) -> None:
    problem = TSPProblem.random_instance(n_cities=n_cities, seed=seed)
    solver = HillClimbing(
        constructor="nearest_neighbor",
        max_iterations=250,
        time_limit=time_limit,
        seed=seed,
    )
    print(solver.solve(problem))


@app.command()
def cvrp(seed: int = 42, n_customers: int = 20, capacity: int = 30, time_limit: float = 2.0) -> None:
    problem = CVRPProblem.random_instance(n_customers=n_customers, seed=seed, capacity=capacity)
    print(AutoSolver(time_limit=time_limit, seed=seed).solve(problem))


@app.command()
def binpack(seed: int = 42, n_items: int = 60, capacity: int = 10, time_limit: float = 2.0) -> None:
    problem = BinPackingProblem.random_instance(n_items=n_items, seed=seed, capacity=capacity)
    print(AutoSolver(time_limit=time_limit, seed=seed).solve(problem))


if __name__ == "__main__":
    app()
