# heurkit

`heurkit` is a small, runnable MVP that demonstrates a clear architecture for heuristic optimization:

- shared heuristic/metaheuristic runtime
- domain-specific problem kernels
- unified API across multiple combinatorial optimization problems

This is intentionally **not** a production solver and **not** a universal mathematical programming system.

## 1. Project Overview

The framework shows how one generic search layer can run on different domains while each domain keeps its own representation and logic.

Supported MVP problem families:

1. Traveling Salesman Problem (TSP)
2. Capacitated Vehicle Routing Problem (CVRP, simple)
3. 1D Bin Packing

## 2. Design Goal

Demonstrate this separation explicitly:

- `heurkit.core` + `heurkit.algorithms`: generic runtime and search logic
- `heurkit.kernels.*`: domain-specific solution structures, moves, evaluators, feasibility rules

The core runtime never needs to know what a city, route, or bin is.

## 3. Key Idea: Shared Runtime + Domain Kernels

Every kernel implements the same interface from `heurkit.core.problem.Problem`:

- `construct(...)`
- `evaluate(...)`
- `is_feasible(...)`
- `iter_moves(...)`
- `apply_move(...)`

All algorithms (`hill_climb`, `tabu`, `simulated_annealing`, `iterated_local_search`) consume only this interface.

## 4. Folder Structure

```text
heurkit/
  __init__.py
  cli.py
  core/
    problem.py
    solution.py
    move.py
    evaluator.py
    runtime.py
    result.py
    stopping.py
    callbacks.py
    random_state.py
  algorithms/
    greedy.py
    hill_climb.py
    tabu.py
    simulated_annealing.py
    iterated_local_search.py
  kernels/
    tsp/
      problem.py
      solution.py
      evaluator.py
      moves.py
      constructors.py
      neighbors.py
    cvrp/
      problem.py
      solution.py
      evaluator.py
      moves.py
      constructors.py
      neighbors.py
    binpacking/
      problem.py
      solution.py
      evaluator.py
      moves.py
      constructors.py
      neighbors.py
  portfolio/
    auto.py
    presets.py
  utils/
    distance.py
    metrics.py
    plotting.py
    io.py
examples/
  tsp_demo.py
  cvrp_demo.py
  binpacking_demo.py
  compare_algorithms.py
tests/
  test_tsp.py
  test_cvrp.py
  test_binpacking.py
  test_runtime.py
  test_algorithms.py
```

## 5. Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional editable install:

```bash
pip install -e .
```

## 6. Quickstart API

### TSP

```python
from heurkit.kernels.tsp.problem import TSPProblem
from heurkit.algorithms.simulated_annealing import SimulatedAnnealing

problem = TSPProblem.random_instance(n_cities=40, seed=7)
solver = SimulatedAnnealing(time_limit=2.0, seed=42)
result = solver.solve(problem)
print(result.best_objective)
```

### CVRP

```python
from heurkit.kernels.cvrp.problem import CVRPProblem
from heurkit.algorithms.tabu import TabuSearch

problem = CVRPProblem.random_instance(n_customers=22, seed=11, capacity=30)
solver = TabuSearch(time_limit=2.0, seed=42)
result = solver.solve(problem)
print(result.best_objective)
```

### Bin Packing

```python
from heurkit.kernels.binpacking.problem import BinPackingProblem
from heurkit.algorithms.hill_climb import HillClimbing

problem = BinPackingProblem.random_instance(n_items=70, seed=17, capacity=10)
solver = HillClimbing(time_limit=2.0, seed=42)
result = solver.solve(problem)
print(result.best_objective)
```

## 7. Available Algorithms

Implemented generic algorithms:

1. `GreedySolver` (constructor wrapper)
2. `HillClimbing`
3. `TabuSearch`
4. `SimulatedAnnealing`
5. `IteratedLocalSearch`

Shared features:

- reproducible seed
- reusable stopping criteria (`max_iterations`, `time_limit`, `no_improvement_iterations`)
- structured `SearchResult` with history and metadata

## 8. AutoSolver / Presets

Use `AutoSolver` for simple preset-based routing:

```python
from heurkit.portfolio.auto import AutoSolver

result = AutoSolver(time_limit=2.0, seed=42).solve(problem)
print(result)
```

Current presets:

- TSP: nearest-neighbor + hill climb / SA
- CVRP: greedy sequential + tabu / SA
- Bin Packing: first-fit decreasing + hill climb / ILS

## 9. Running Tests

```bash
pytest
```

## 10. Running Demos

```bash
python examples/tsp_demo.py
python examples/cvrp_demo.py
python examples/binpacking_demo.py
python examples/compare_algorithms.py
```

`compare_algorithms.py` prints summary tables and saves best-so-far plots under `artifacts/`.

## 11. Optional CLI

```bash
heurkit tsp --seed 42 --n-cities 35 --time-limit 2
heurkit cvrp --seed 42 --n-customers 20 --capacity 30 --time-limit 2
heurkit binpack --seed 42 --n-items 60 --capacity 10 --time-limit 2
```

(or `python -m heurkit.cli ...`)

## 12. Current Limitations

- no exact optimization guarantees
- kernels are intentionally simplified
- CVRP has only capacity constraints (no time windows)
- move evaluation is full recomputation (no delta-eval optimization)
- neighborhoods are not aggressively pruned for large-scale instances

## 13. Future Extensions

- richer neighborhoods and adaptive move selection
- more robust acceptance/memory policies
- parallel multi-start portfolio execution
- additional kernels (flow-shop, scheduling, knapsack variants)
- better experiment tracking and benchmark harnesses

