"""KRNA / Bounds-Aware Finite-Difference Gradients
================================================
Shared probing kernel for the gradient-guided exploitation phase of SKROA
(single-objective) and MO-SKROA (scalarized multi-objective).

Every perturbed probe point is guaranteed to stay inside the declared search
bounds: user objective functions may be undefined outside them (log of
non-positives, sqrt of negatives, division by a span term, ...). Probe
directions are chosen per coordinate — +h where there is room above, -h where
there is room below, and no probe where the coordinate cannot move by h in
either direction (gradient reported as 0 there).
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from krna.types import Evaluator


def bounds_aware_gradient(
    evaluator: Callable[[np.ndarray], np.ndarray] | Evaluator,
    positions: np.ndarray,
    base_fitness: np.ndarray,
    low: float,
    high: float,
    h: float,
) -> np.ndarray:
    """Vectorized forward/backward finite-difference gradient for N agents.

    The kernel makes one batched call with ``N * D`` probe points. Time
    complexity is ``O(N * D)`` evaluator calls plus ``O(N * D^2)`` memory for
    the probe matrix.

    Args:
        evaluator: Callable mapping an ``(M, D)`` position matrix to ``(M,)``
            scalar fitness values (already scalarized for multi-objective use).
        positions: Agent coordinates of shape ``(N, D)``.
        base_fitness: Scalar fitness at ``positions`` of shape ``(N,)``.
        low: Lower search bound (shared across dimensions).
        high: Upper search bound (shared across dimensions).
        h: Positive finite-difference step size.

    Returns:
        Gradient estimates of shape ``(N, D)``; entries with no feasible probe
        direction are 0.

    Raises:
        ValueError: If shapes or bounds/step values are invalid.
    """
    positions_arr = np.asarray(positions, dtype=np.float64)
    base_arr = np.asarray(base_fitness, dtype=np.float64)

    if positions_arr.ndim != 2:
        raise ValueError(
            f"positions must be 2D with shape (N, D), got {positions_arr.shape}"
        )
    n1, d = positions_arr.shape
    if base_arr.shape != (n1,):
        raise ValueError(
            f"base_fitness must have shape ({n1},), got {base_arr.shape}"
        )
    low_f, high_f, h_f = float(low), float(high), float(h)
    if not (math.isfinite(low_f) and math.isfinite(high_f)) or not high_f > low_f:
        raise ValueError(f"bounds must be finite with high > low, got ({low}, {high})")
    if not math.isfinite(h_f) or h_f <= 0.0:
        raise ValueError(f"h must be finite and > 0, got {h!r}")

    if n1 == 0:
        return np.empty((0, d), dtype=np.float64)

    # Sign per (agent, coordinate): +1 probe up, -1 probe down, 0 no probe
    probe_sign = np.where(
        (high_f - positions_arr) >= h_f,
        1.0,
        np.where((positions_arr - low_f) >= h_f, -1.0, 0.0),
    )

    pos_expanded = np.tile(positions_arr[:, np.newaxis, :], (1, d, 1))
    perturbation = np.eye(d) * h_f * probe_sign[:, np.newaxis, :]
    pos_perturbed = pos_expanded + perturbation

    flat_perturbed = pos_perturbed.reshape(n1 * d, d)
    flat_fitness = np.asarray(evaluator(flat_perturbed), dtype=np.float64)
    if flat_fitness.shape != (n1 * d,):
        raise ValueError(
            f"Evaluator must return shape ({n1 * d},) for gradient probes, "
            f"got {flat_fitness.shape}"
        )

    f_perturbed = flat_fitness.reshape(n1, d)
    denom = h_f * probe_sign
    grad = (f_perturbed - base_arr[:, np.newaxis]) / np.where(denom == 0.0, 1.0, denom)
    grad[probe_sign == 0.0] = 0.0

    return grad
