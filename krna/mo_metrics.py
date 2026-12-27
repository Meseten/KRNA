"""KRNA / Multi-Objective Quality Metrics
==============================================================================
NumPy-only quality indicators for two-objective Pareto fronts:

* :func:`hypervolume_2d` — exact 2D hypervolume relative to a reference point.
* :func:`inverted_generational_distance` — average distance from a reference
  front to a computed front.

Lower IGD is better; higher hypervolume is better.
"""

from __future__ import annotations

import numpy as np


def hypervolume_2d(
    fitness: np.ndarray, reference_point: tuple[float, float] | np.ndarray
) -> float:
    """Compute the exact 2D hypervolume dominated by a front (minimization).

    Only non-dominated points that lie strictly below the reference point
    contribute. Time complexity is ``O(n log n)``.

    Args:
        fitness: Objective matrix of shape ``(N, 2)``.
        reference_point: ``(ref_1, ref_2)`` upper corner.

    Returns:
        Dominated area as a float.

    Raises:
        ValueError: If shapes or values are invalid.
    """
    arr = np.asarray(fitness, dtype=np.float64)
    ref = np.asarray(reference_point, dtype=np.float64).ravel()
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"fitness must have shape (N, 2), got {arr.shape}")
    if ref.shape != (2,):
        raise ValueError(f"reference_point must have 2 values, got {ref.shape}")
    if not (np.all(np.isfinite(arr)) and np.all(np.isfinite(ref))):
        raise ValueError("fitness and reference_point must be finite")
    if arr.shape[0] == 0:
        return 0.0

    points = arr[
        (arr[:, 0] < ref[0]) & (arr[:, 1] < ref[1])
    ]
    if points.shape[0] == 0:
        return 0.0

    # Sort by objective 1 ascending, keep only strictly improving objective 2.
    order = np.argsort(points[:, 0], kind="stable")
    points = points[order]
    keep = [0]
    best_f2 = points[0, 1]
    for idx in range(1, points.shape[0]):
        if points[idx, 1] < best_f2:
            keep.append(idx)
            best_f2 = points[idx, 1]
    front = points[keep]

    area = 0.0
    prev_f2 = ref[1]
    for f1, f2 in front:
        area += (ref[0] - f1) * (prev_f2 - f2)
        prev_f2 = f2
    return float(area)


def inverted_generational_distance(
    fitness: np.ndarray, reference_front: np.ndarray
) -> float:
    """Compute the IGD of a computed front against a reference front.

    ``IGD = (1/|R|) * sum_{r in R} min_{f in F} ||r - f||_2``

    Args:
        fitness: Computed objective matrix of shape ``(N, M)``.
        reference_front: True Pareto front of shape ``(R, M)``.

    Returns:
        IGD value (0.0 means the reference front is matched exactly).

    Raises:
        ValueError: If shapes mismatch, are empty, or values are non-finite.
    """
    front = np.asarray(fitness, dtype=np.float64)
    ref = np.asarray(reference_front, dtype=np.float64)
    if front.ndim != 2 or ref.ndim != 2:
        raise ValueError("fitness and reference_front must be 2D arrays")
    if front.shape[1] != ref.shape[1]:
        raise ValueError(
            f"Objective dimension mismatch: {front.shape[1]} vs {ref.shape[1]}"
        )
    if front.shape[0] == 0 or ref.shape[0] == 0:
        raise ValueError("fitness and reference_front must be non-empty")
    if not (np.all(np.isfinite(front)) and np.all(np.isfinite(ref))):
        raise ValueError("fitness and reference_front must be finite")

    distances = np.linalg.norm(ref[:, np.newaxis, :] - front[np.newaxis, :, :], axis=2)
    return float(np.mean(np.min(distances, axis=1)))
