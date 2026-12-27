"""KRNA / SKROA Mathematical Operators & Kernels
==============================================================================
Provides vectorized NumPy kernels for:
  1. Lévy-flight step generation via Mantegna's algorithm (State 0 exploration).
  2. Sympodial Clamping anti-collision repulsion vector (swarm diversity).
  3. Culm-Abortion dynamic memory pruning and trajectory reallocation.

All functions are stateless, deterministic given a seeded
:class:`numpy.random.Generator`, and validate their inputs.
"""

from __future__ import annotations

import math
import numbers

import numpy as np

from krna._validation import validate_bounds


def _is_real(value: object) -> bool:
    """True for real numbers, excluding booleans."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def levy_flight_step(
    shape: tuple[int, ...],
    beta: float = 1.5,
    scale: float = 1.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate vectorized Lévy-flight step increments (Mantegna's algorithm).

    Formula:
        step = scale * (u / |v|^(1 / beta))
        u ~ N(0, sigma_u^2), v ~ N(0, 1)
        sigma_u = [ (Gamma(1+beta) * sin(pi*beta/2)) /
                    (Gamma((1+beta)/2) * beta * 2^((beta-1)/2)) ]^(1/beta)

    Args:
        shape: Output array shape, typically ``(N, D)``. Every entry must be
            a positive integer.
        beta: Stability parameter in ``(0.0, 2.0]``. Default is 1.5.
        scale: Finite, non-negative multiplicative scale for step magnitude.
        rng: NumPy random generator. A fresh unseeded generator is created
            when omitted.

    Returns:
        Array of step increments with shape ``shape`` and dtype ``float64``.

    Raises:
        ValueError: If ``beta`` is outside ``(0, 2]``, ``scale`` is negative
            or non-finite, or ``shape`` contains invalid dimensions.
    """
    if not _is_real(beta) or not 0.0 < float(beta) <= 2.0:
        raise ValueError(f"Lévy flight beta parameter must be in (0, 2], got {beta}")
    beta = float(beta)

    if not _is_real(scale) or not math.isfinite(float(scale)) or float(scale) < 0.0:
        raise ValueError(f"scale must be finite and >= 0, got {scale!r}")
    scale = float(scale)

    if not isinstance(shape, tuple) or not shape:
        raise ValueError(f"shape must be a non-empty tuple of ints, got {shape!r}")
    for size in shape:
        if (
            isinstance(size, bool)
            or not isinstance(size, numbers.Integral)
            or int(size) < 1
        ):
            raise ValueError(f"shape entries must be positive ints, got {shape!r}")
    shape = tuple(int(size) for size in shape)

    if rng is None:
        rng = np.random.default_rng()

    num = math.gamma(1.0 + beta) * np.sin(np.pi * beta / 2.0)
    den = math.gamma((1.0 + beta) / 2.0) * beta * (2.0 ** ((beta - 1.0) / 2.0))
    sigma_u = (num / den) ** (1.0 / beta)

    u = rng.normal(loc=0.0, scale=sigma_u, size=shape)
    v = rng.normal(loc=0.0, scale=1.0, size=shape)

    # Offset the denominator to avoid division by zero.
    step = scale * (u / (np.abs(v) ** (1.0 / beta) + 1e-12))
    return step


def apply_sympodial_clamping(
    positions: np.ndarray,
    fitness: np.ndarray,
    epsilon_clamp: float,
    eta: float = 0.1,
    delta: float = 1e-8,
    bounds: tuple[float, float] | None = None,
    symmetric: bool = False,
) -> np.ndarray:
    """Apply vectorized Sympodial Clamping (anti-collision repulsion).

    For every pair ``(i, j)`` with ``||x_i - x_j||_2 < epsilon_clamp`` and
    ``f(x_i) > f(x_j)`` (``i`` is weaker in minimization), agent ``i`` gets a
    unit direction away from ``j``::

        u_ij = (x_i - x_j) / (||x_i - x_j||_2 + delta)

    The unit vectors are summed per agent, then the total displacement is
    capped at ``eta`` in Euclidean norm. Equal-fitness pairs use a deterministic
    index tie-break. Coincident agents separate along the first coordinate.
    With ``symmetric=True``, both agents in a close pair move apart by half of
    each direction, removing ranking bias in multi-objective runs.

    Uses the squared-distance identity (no ``N x N x D`` tensor): time is
    ``O(N^2 D)`` and peak memory is ``O(N^2 + N D)``.

    Args:
        positions: Swarm coordinate matrix of shape ``(N, D)``.
        fitness: Scalar fitness array of shape ``(N,)``.
        epsilon_clamp: Non-negative repulsion trigger distance.
        eta: Non-negative maximum repulsion magnitude per agent.
        delta: Positive conditioning scalar to prevent division by zero.
        bounds: Optional ``(low, high)`` pair used to clip displaced agents.
        symmetric: Repel both agents in a close pair instead of only the
            weaker agent.

    Returns:
        Updated coordinate matrix of shape ``(N, D)``.

    Raises:
        ValueError: If inputs have incompatible shapes or invalid parameters.
    """
    positions_arr = np.asarray(positions, dtype=np.float64)
    fitness_arr = np.asarray(fitness, dtype=np.float64)

    if positions_arr.ndim != 2:
        raise ValueError(
            f"positions must be 2D with shape (N, D), got {positions_arr.shape}"
        )
    if fitness_arr.ndim != 1 or fitness_arr.shape[0] != positions_arr.shape[0]:
        raise ValueError(
            f"fitness must be 1D with shape ({positions_arr.shape[0]},), "
            f"got {fitness_arr.shape}"
        )
    if not _is_real(epsilon_clamp) or not math.isfinite(float(epsilon_clamp)) or float(epsilon_clamp) < 0.0:
        raise ValueError(
            f"epsilon_clamp must be finite and >= 0, got {epsilon_clamp!r}"
        )
    if not _is_real(eta) or not math.isfinite(float(eta)) or float(eta) < 0.0:
        raise ValueError(f"eta must be finite and >= 0, got {eta!r}")
    if not _is_real(delta) or not math.isfinite(float(delta)) or float(delta) <= 0.0:
        raise ValueError(f"delta must be finite and > 0, got {delta!r}")

    epsilon_clamp_f = float(epsilon_clamp)
    eta_f = float(eta)
    delta_f = float(delta)
    if bounds is not None:
        low, high = validate_bounds(bounds)

    n_agents = positions_arr.shape[0]

    # Squared distances via the identity ||a - b||^2 = |a|^2 + |b|^2 - 2 a.b
    sq_norms = np.sum(positions_arr**2, axis=1)
    dist_sq = sq_norms[:, np.newaxis] + sq_norms[np.newaxis, :] - 2.0 * (
        positions_arr @ positions_arr.T
    )
    np.maximum(dist_sq, 0.0, out=dist_sq)
    dist = np.sqrt(dist_sq)

    row_idx = np.arange(n_agents)[:, np.newaxis]
    col_idx = np.arange(n_agents)[np.newaxis, :]
    close = dist < epsilon_clamp_f

    if symmetric:
        # One entry per unordered pair; both agents move apart (diagonal excluded).
        active = close & (row_idx < col_idx)
    else:
        # Diagonal entries never satisfy weaker, so self-pairs are ignored.
        weaker = (fitness_arr[:, np.newaxis] > fitness_arr[np.newaxis, :]) | (
            (fitness_arr[:, np.newaxis] == fitness_arr[np.newaxis, :])
            & (row_idx < col_idx)
        )
        active = close & weaker

    rows, cols = np.nonzero(active)
    diffs = positions_arr[rows] - positions_arr[cols]  # (P, D)
    pair_dist = dist[rows, cols]
    unit = np.zeros_like(diffs)
    nonzero = pair_dist > 0.0
    unit[nonzero] = diffs[nonzero] / (pair_dist[nonzero, np.newaxis] + delta_f)
    if np.any(~nonzero):
        # Coincident agents separate deterministically along the first axis.
        unit[~nonzero, 0] = 1.0

    raw_disp = np.zeros_like(positions_arr)
    if symmetric:
        np.add.at(raw_disp, rows, 0.5 * unit)
        np.add.at(raw_disp, cols, -0.5 * unit)
    else:
        np.add.at(raw_disp, rows, unit)

    norms = np.linalg.norm(raw_disp, axis=1, keepdims=True)
    # Cap each agent's total displacement at eta (raw_disp is 0 when norm is 0).
    displacement = raw_disp * np.minimum(1.0, eta_f / np.maximum(norms, 1e-12))
    updated_positions = positions_arr + displacement

    if bounds is not None:
        updated_positions = np.clip(updated_positions, low, high)

    return updated_positions


def apply_culm_abortion(
    positions: np.ndarray,
    current_fitness: np.ndarray,
    previous_fitness: np.ndarray,
    states: np.ndarray,
    stagnation_counters: np.ndarray,
    global_best_position: np.ndarray,
    tau_stagnation: float,
    max_stagnation_steps: int,
    bounds: tuple[float, float],
    dispersion_scale: float = 0.3,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply dynamic memory pruning (Culm-Abortion) to stalled exploiters.

    Improvement is measured relative to the previous fitness::

        threshold_i = tau_stagnation * max(|previous_fitness_i|, 1.0)

    A State-1 agent whose signed improvement ``previous - current`` stays
    below ``threshold_i`` for ``max_stagnation_steps`` consecutive iterations
    is aborted: its state resets to 0, its counter resets to 0, and its
    coordinates are respawned from a Gaussian around ``global_best_position``
    clipped to ``bounds``. Relative thresholds keep the rule invariant to the
    scale of the objective.

    Args:
        positions: Current agent positions of shape ``(N, D)``.
        current_fitness: Latest fitness array of shape ``(N,)``.
        previous_fitness: Previous fitness array of shape ``(N,)``.
        states: State indicators of shape ``(N,)`` with values in ``{0, 1}``.
        stagnation_counters: Stalled-iteration counters of shape ``(N,)``.
        global_best_position: Best-known coordinates of shape ``(D,)``.
        tau_stagnation: Non-negative relative improvement threshold.
        max_stagnation_steps: Positive number of stalled steps before abort.
        bounds: ``(low, high)`` valid search bounds.
        dispersion_scale: Non-negative Gaussian respawn scale, relative to
            the domain span.
        rng: NumPy random generator.

    Returns:
        Tuple ``(updated_positions, updated_states, updated_counters,
        aborted_mask)``.

    Raises:
        ValueError: If arrays have incompatible shapes or invalid parameters.
    """
    pos_in = np.asarray(positions, dtype=np.float64)
    cur_fit = np.asarray(current_fitness, dtype=np.float64)
    prev_fit = np.asarray(previous_fitness, dtype=np.float64)
    states_in = np.asarray(states, dtype=int)
    counters_in = np.asarray(stagnation_counters, dtype=int)
    best_pos = np.asarray(global_best_position, dtype=np.float64)

    if pos_in.ndim != 2:
        raise ValueError(f"positions must be 2D (N, D), got shape {pos_in.shape}")
    n_agents, dim = pos_in.shape
    expected_1d = (n_agents,)
    for name, arr in (
        ("current_fitness", cur_fit),
        ("previous_fitness", prev_fit),
        ("states", states_in),
        ("stagnation_counters", counters_in),
    ):
        if arr.shape != expected_1d:
            raise ValueError(f"{name} must have shape {expected_1d}, got {arr.shape}")
    if best_pos.shape != (dim,):
        raise ValueError(
            f"global_best_position must have shape ({dim},), got {best_pos.shape}"
        )
    if not np.all(np.isin(states_in, (0, 1))):
        raise ValueError("states must contain only 0 and 1")
    if not _is_real(tau_stagnation) or not math.isfinite(float(tau_stagnation)) or float(tau_stagnation) < 0.0:
        raise ValueError(
            f"tau_stagnation must be finite and >= 0, got {tau_stagnation!r}"
        )
    if (
        isinstance(max_stagnation_steps, bool)
        or not isinstance(max_stagnation_steps, numbers.Integral)
        or int(max_stagnation_steps) < 1
    ):
        raise ValueError(
            f"max_stagnation_steps must be an integer >= 1, "
            f"got {max_stagnation_steps!r}"
        )
    if (
        not _is_real(dispersion_scale)
        or not math.isfinite(float(dispersion_scale))
        or float(dispersion_scale) < 0.0
    ):
        raise ValueError(
            f"dispersion_scale must be finite and >= 0, got {dispersion_scale!r}"
        )
    low, high = validate_bounds(bounds)

    if rng is None:
        rng = np.random.default_rng()

    max_steps = int(max_stagnation_steps)
    tau_f = float(tau_stagnation)

    pos_out = np.copy(pos_in)
    states_out = np.copy(states_in)
    counters_out = np.copy(counters_in)

    # 1. Signed minimization progress: positive means fitness improved.
    delta_f = prev_fit - cur_fit
    # 2. Relative stagnation threshold (scale invariant).
    effective_tau = tau_f * np.maximum(np.abs(prev_fit), 1.0)

    stagnant_mask = (states_out == 1) & (delta_f < effective_tau)
    progress_mask = (states_out == 1) & (delta_f >= effective_tau)

    # 3. Update stagnation counters.
    counters_out[stagnant_mask] += 1
    counters_out[progress_mask] = 0
    counters_out[states_out == 0] = 0

    # 4. Trigger Culm-Abortion for threshold breakers.
    aborted_mask = (states_out == 1) & (counters_out >= max_steps)
    num_aborted = int(np.sum(aborted_mask))

    if num_aborted > 0:
        sigma = float(dispersion_scale) * (high - low)

        respawn_offsets = rng.normal(
            loc=0.0, scale=sigma, size=(num_aborted, pos_out.shape[1])
        )
        new_coords = np.expand_dims(best_pos, axis=0) + respawn_offsets

        pos_out[aborted_mask] = np.clip(new_coords, low, high)
        states_out[aborted_mask] = 0
        counters_out[aborted_mask] = 0

    return pos_out, states_out, counters_out, aborted_mask
