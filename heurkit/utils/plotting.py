"""Plot helpers for best-so-far histories."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from heurkit.core.result import SearchResult


def plot_histories(results: list[SearchResult], output_path: str | Path) -> Path:
    """Plot multiple best-so-far curves into one figure."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 4.5))
    for result in results:
        if not result.history:
            continue
        x = list(range(len(result.history)))
        plt.plot(x, result.history, label=result.algorithm_name)

    plt.xlabel("Iteration")
    plt.ylabel("Best objective")
    plt.title("Search Progress")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output)
    plt.close()
    return output
