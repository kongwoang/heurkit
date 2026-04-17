"""Basic IO helpers for results and generated data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from heurkit.core.result import SearchResult


def save_result_json(result: SearchResult, path: str | Path) -> Path:
    """Serialize SearchResult into a JSON file."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "algorithm_name": result.algorithm_name,
        "problem_name": result.problem_name,
        "best_objective": result.best_objective,
        "is_feasible": result.is_feasible,
        "iterations": result.iterations,
        "runtime_seconds": result.runtime_seconds,
        "history": result.history,
        "metadata": result.metadata,
    }
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output


def save_json(data: dict[str, Any], path: str | Path) -> Path:
    """Save generic dictionary as JSON."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return output
