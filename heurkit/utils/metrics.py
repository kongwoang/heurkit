"""Simple reporting utilities."""

from __future__ import annotations

from heurkit.core.result import SearchResult


def summarize_results(results: list[SearchResult]) -> list[dict[str, object]]:
    """Convert SearchResult objects into serializable summary rows."""
    rows: list[dict[str, object]] = []
    for result in results:
        rows.append(
            {
                "algorithm": result.algorithm_name,
                "problem": result.problem_name,
                "objective": round(result.best_objective, 4),
                "feasible": result.is_feasible,
                "iterations": result.iterations,
                "runtime_s": round(result.runtime_seconds, 4),
            }
        )
    return rows


def format_table(rows: list[dict[str, object]]) -> str:
    """Render rows as a plain-text table."""
    if not rows:
        return "(no rows)"

    headers = list(rows[0].keys())
    widths = {
        h: max(len(str(h)), max(len(str(row.get(h, ""))) for row in rows))
        for h in headers
    }

    def fmt(row: dict[str, object]) -> str:
        return " | ".join(str(row.get(h, "")).ljust(widths[h]) for h in headers)

    head = " | ".join(h.ljust(widths[h]) for h in headers)
    sep = "-+-".join("-" * widths[h] for h in headers)
    body = "\n".join(fmt(r) for r in rows)
    return f"{head}\n{sep}\n{body}"
