"""Bin packing demo."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from heurkit.algorithms.hill_climb import HillClimbing
from heurkit.algorithms.iterated_local_search import IteratedLocalSearch
from heurkit.kernels.binpacking.problem import BinPackingProblem
from heurkit.portfolio.auto import AutoSolver


def main() -> None:
    problem = BinPackingProblem.random_instance(n_items=70, seed=17, capacity=10)

    hc = HillClimbing(
        constructor="first_fit_decreasing",
        max_iterations=180,
        time_limit=2.0,
        seed=42,
        neighborhood_sample=180,
    )
    ils = IteratedLocalSearch(
        constructor="first_fit_decreasing",
        max_iterations=180,
        time_limit=2.0,
        seed=42,
        perturbation_strength=2,
    )
    auto = AutoSolver(time_limit=2.0, seed=42)

    for result in [hc.solve(problem), ils.solve(problem), auto.solve(problem)]:
        print(result)


if __name__ == "__main__":
    main()
