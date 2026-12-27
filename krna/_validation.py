"""Shared input validation and evaluation-counting helpers.

Every optimizer in KRNA uses these helpers so that configuration errors fail
immediately with the same, descriptive ``ValueError`` messages and every
candidate point handed to a user evaluator is counted.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from krna.types import Bounds, Evaluator


def validate_bounds(bounds: Any) -> Bounds:
    """Return ``(low, high)`` as finite floats with ``high > low``."""
    try:
        low, high = bounds
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"bounds must be a (low, high) pair, got {bounds!r}"
        ) from exc
    low_f, high_f = float(low), float(high)
    if not (math.isfinite(low_f) and math.isfinite(high_f)) or not high_f > low_f:
        raise ValueError(f"bounds must be finite with high > low, got {bounds!r}")
    return low_f, high_f


def validate_positive_int(name: str, value: Any, minimum: int = 1) -> int:
    """Validate an integer setting and return it as a plain ``int``."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")  # noqa: TRY004
    value_int = int(value)
    if value_int < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value_int}")
    return value_int


def validate_non_negative(name: str, value: Any) -> float:
    """Validate a finite, non-negative float setting."""
    value_f = float(value)
    if not math.isfinite(value_f) or value_f < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return value_f


def validate_seed(seed: Any) -> int | None:
    """Validate a random seed accepted by :class:`numpy.random.Generator`."""
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer or None, got {seed!r}")  # noqa: TRY004
    return int(seed)


def validate_search_config(
    bounds: Any,
    dim: Any,
    n_agents: Any,
    max_iters: Any,
) -> tuple[Bounds, int, int, int]:
    """Validate the settings shared by SKROA, MO-SKROA, and PSO."""
    validated_bounds = validate_bounds(bounds)
    validated_dim = validate_positive_int("dim", dim)
    validated_agents = validate_positive_int("n_agents", n_agents)
    validated_iters = validate_positive_int("max_iters", max_iters)
    return validated_bounds, validated_dim, validated_agents, validated_iters


class CountingEvaluator:
    """Wrap an evaluator and count every candidate point it receives.

    The counter covers both swarm evaluations and gradient probes. Call
    :meth:`reset` before each optimization run to report per-run totals.
    """

    def __init__(self, evaluator: Evaluator) -> None:
        if not callable(evaluator):
            raise TypeError(
                f"evaluator must be callable, got {type(evaluator).__name__}"
            )
        self._evaluator = evaluator
        self.count = 0

    def reset(self) -> None:
        """Set the evaluation counter back to zero."""
        self.count = 0

    def __call__(self, X: np.ndarray) -> np.ndarray:
        batch = np.atleast_2d(np.asarray(X))
        self.count += int(batch.shape[0])
        return np.asarray(self._evaluator(X), dtype=np.float64)
