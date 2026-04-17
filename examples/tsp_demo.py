"""TSP demo."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from heurkit.algorithms.hill_climb import HillClimbing
from heurkit.algorithms.simulated_annealing import SimulatedAnnealing
from heurkit.kernels.tsp.problem import TSPProblem
from heurkit.portfolio.auto import AutoSolver


def main() -> None:
    problem = TSPProblem.random_instance(n_cities=40, seed=7)

    hc = HillClimbing(
        constructor="nearest_neighbor",
        max_iterations=250,
        time_limit=2.0,
        seed=42,
        neighborhood_sample=220,
    )
    sa = SimulatedAnnealing(
        constructor="nearest_neighbor",
        max_iterations=700,
        time_limit=2.0,
        seed=42,
        initial_temperature=8.0,
    )
    auto = AutoSolver(time_limit=2.0, seed=42)

    results = [hc.solve(problem), sa.solve(problem), auto.solve(problem)]

    for result in results:
        print(result)


if __name__ == "__main__":
    main()
