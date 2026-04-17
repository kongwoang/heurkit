"""Reusable stopping criteria."""

from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass(slots=True)
class StoppingCriteria:
    """Common stopping logic used by all algorithms."""

    max_iterations: int | None = None
    max_seconds: float | None = None
    no_improvement_iterations: int | None = None

    def should_stop(
        self,
        iteration: int,
        start_time: float,
        last_improvement_iteration: int,
    ) -> bool:
        """Return True when any configured stopping rule is triggered."""
        if self.max_iterations is not None and iteration >= self.max_iterations:
            return True
        if self.max_seconds is not None and (time.perf_counter() - start_time) >= self.max_seconds:
            return True
        if (
            self.no_improvement_iterations is not None
            and (iteration - last_improvement_iteration) >= self.no_improvement_iterations
        ):
            return True
        return False
