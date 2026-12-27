"""KRNA / Multi-Objective Benchmarks
==============================================================================
Provides vectorized NumPy implementations of the canonical ZDT test suite for
multi-objective optimization (ZDT1, ZDT2). These are standard mathematical
test functions implemented directly from their published definitions.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MOBenchmarkFunction:
    """Immutable specification for a multi-objective test landscape.

    Attributes:
        name: Clean identifier for telemetry and plotting.
        evaluator: Callable mapping ``(N, D)`` positions to ``(N, M)``
            objective values.
        bounds: ``(low, high)`` search bounds shared by all dimensions.
        n_objectives: Number of objectives ``M``.
    """

    name: str
    evaluator: Callable[[np.ndarray], np.ndarray]
    bounds: tuple[float, float]
    n_objectives: int


def _ensure_2d(x: np.ndarray) -> np.ndarray:
    """Return ``x`` as a 2D ``(N, D)`` array, promoting 1D input."""
    if x.ndim == 1:
        return x[np.newaxis, :]
    if x.ndim == 2:
        return x
    raise ValueError(f"Input array must be 1D or 2D, got shape {x.shape}")


def zdt1(x: np.ndarray) -> np.ndarray:
    """Evaluate the ZDT1 benchmark (2 objectives, convex Pareto front).

    Args:
        x: Positions with ``x_i`` in ``[0, 1]``; shape ``(N, D)`` or ``(D,)``.

    Returns:
        Objective matrix of shape ``(N, 2)``.

    Raises:
        ValueError: If ``D < 2``.
    """
    arr = _ensure_2d(np.asarray(x, dtype=np.float64))
    _n_samples, dim = arr.shape
    if dim < 2:
        raise ValueError("ZDT functions require dimensionality D >= 2.")

    f1 = arr[:, 0]
    g = 1.0 + 9.0 * np.sum(arr[:, 1:], axis=1) / (dim - 1.0)
    f2 = g * (1.0 - np.sqrt(f1 / g))

    return np.column_stack((f1, f2))


def zdt2(x: np.ndarray) -> np.ndarray:
    """Evaluate the ZDT2 benchmark (2 objectives, non-convex Pareto front).

    Args:
        x: Positions with ``x_i`` in ``[0, 1]``; shape ``(N, D)`` or ``(D,)``.

    Returns:
        Objective matrix of shape ``(N, 2)``.

    Raises:
        ValueError: If ``D < 2``.
    """
    arr = _ensure_2d(np.asarray(x, dtype=np.float64))
    _n_samples, dim = arr.shape
    if dim < 2:
        raise ValueError("ZDT functions require dimensionality D >= 2.")

    f1 = arr[:, 0]
    g = 1.0 + 9.0 * np.sum(arr[:, 1:], axis=1) / (dim - 1.0)
    f2 = g * (1.0 - (f1 / g) ** 2)

    return np.column_stack((f1, f2))


ZDT1_BENCHMARK = MOBenchmarkFunction(
    name="ZDT1", evaluator=zdt1, bounds=(0.0, 1.0), n_objectives=2
)
ZDT2_BENCHMARK = MOBenchmarkFunction(
    name="ZDT2", evaluator=zdt2, bounds=(0.0, 1.0), n_objectives=2
)


def zdt1_pareto_front(n_points: int = 100) -> np.ndarray:
    """Sample the true ZDT1 Pareto front ``f2 = 1 - sqrt(f1)`` on ``[0, 1]``."""
    if n_points < 1:
        raise ValueError(f"n_points must be >= 1, got {n_points}")
    f1 = np.linspace(0.0, 1.0, n_points)
    return np.column_stack((f1, 1.0 - np.sqrt(f1)))


def zdt2_pareto_front(n_points: int = 100) -> np.ndarray:
    """Sample the true ZDT2 Pareto front ``f2 = 1 - f1^2`` on ``[0, 1]``."""
    if n_points < 1:
        raise ValueError(f"n_points must be >= 1, got {n_points}")
    f1 = np.linspace(0.0, 1.0, n_points)
    return np.column_stack((f1, 1.0 - f1**2))
