"""CVRP demo."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from heurkit.algorithms.tabu import TabuSearch
from heurkit.kernels.cvrp.problem import CVRPProblem
from heurkit.portfolio.auto import AutoSolver


def main() -> None:
    problem = CVRPProblem.random_instance(n_customers=22, seed=11, capacity=30)

    tabu = TabuSearch(
        constructor="greedy",
        max_iterations=220,
        time_limit=2.0,
        seed=42,
        tabu_tenure=20,
    )
    auto = AutoSolver(time_limit=2.0, seed=42)

    for result in [tabu.solve(problem), auto.solve(problem)]:
        print(result)


if __name__ == "__main__":
    main()
