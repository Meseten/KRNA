"""KRNA / Benchmarking Baselines
==============================================================================
Implements a vectorized, standard Particle Swarm Optimization (PSO) algorithm
for head-to-head performance comparison against SKROA.
"""

from __future__ import annotations

import time

import numpy as np

from krna._validation import (
    CountingEvaluator,
    validate_non_negative,
    validate_search_config,
    validate_seed,
)
from krna.types import Bounds, Evaluator, OptimizationResult


class PSO:
    """Global-best Particle Swarm Optimization with decaying inertia weight.

    Uses the standard update rules with ``w`` decaying linearly from ``w_max``
    to ``w_min`` across the iteration budget and velocity clamps at 10% of the
    domain span.

    Args:
        evaluator: Callable mapping an ``(N, D)`` position matrix to an
            ``(N,)`` array of fitness values to minimize.
        bounds: Inclusive ``(low, high)`` search bounds shared by all
            dimensions.
        dim: Number of decision variables (``>= 1``).
        n_agents: Swarm size (``>= 1``).
        max_iters: Iteration budget (``>= 1``).
        w_max: Initial inertia weight (``>= w_min``).
        w_min: Final inertia weight (``>= 0``).
        c1: Cognitive acceleration coefficient (``>= 0``).
        c2: Social acceleration coefficient (``>= 0``).
        seed: Seed for the NumPy random generator.

    Raises:
        TypeError: If ``evaluator`` is not callable.
        ValueError: If any setting is outside its documented range.
    """

    def __init__(
        self,
        evaluator: Evaluator,
        bounds: Bounds,
        dim: int,
        n_agents: int = 50,
        max_iters: int = 1000,
        w_max: float = 0.9,
        w_min: float = 0.4,
        c1: float = 2.0,
        c2: float = 2.0,
        seed: int | None = 42,
    ) -> None:
        validated_bounds, validated_dim, validated_agents, validated_iters = (
            validate_search_config(bounds, dim, n_agents, max_iters)
        )
        self.bounds: Bounds = validated_bounds
        self.dim: int = validated_dim
        self.n_agents: int = validated_agents
        self.max_iters: int = validated_iters

        self.w_max = validate_non_negative("w_max", w_max)
        self.w_min = validate_non_negative("w_min", w_min)
        if self.w_min > self.w_max:
            raise ValueError(
                f"w_min must be <= w_max, got w_min={self.w_min}, w_max={self.w_max}"
            )
        self.c1 = validate_non_negative("c1", c1)
        self.c2 = validate_non_negative("c2", c2)

        self.rng = np.random.default_rng(validate_seed(seed))

        self._counter = CountingEvaluator(evaluator)
        self.evaluator = self._counter

    def _evaluate(self, positions: np.ndarray) -> np.ndarray:
        """Evaluate one swarm batch and enforce the evaluator output contract."""
        fitness = np.asarray(self.evaluator(positions), dtype=np.float64)
        if fitness.shape != (self.n_agents,):
            raise ValueError(
                f"Evaluator must map ({self.n_agents}, {self.dim}) positions to "
                f"shape ({self.n_agents},) fitness; got shape {fitness.shape}"
            )
        if not np.all(np.isfinite(fitness)):
            raise ValueError("Evaluator returned non-finite fitness values")
        return fitness

    def optimize(self) -> OptimizationResult:
        """Run the PSO optimization loop.

        Returns:
            Dictionary with the best position and fitness, the per-iteration
            convergence curve, elapsed milliseconds, a zero abort count (for a
            uniform result signature with SKROA), and total evaluator calls.
        """
        low, high = self.bounds
        v_max = 0.1 * (high - low)

        self._counter.reset()
        positions = self.rng.uniform(low, high, size=(self.n_agents, self.dim))
        velocities = self.rng.uniform(-v_max, v_max, size=(self.n_agents, self.dim))

        p_best_pos = np.copy(positions)
        p_best_fit = self._evaluate(positions)
        current_fitness = p_best_fit.copy()

        best_idx = int(np.argmin(p_best_fit))
        g_best_pos = np.copy(p_best_pos[best_idx])
        g_best_fit = float(p_best_fit[best_idx])

        convergence_curve = np.zeros(self.max_iters, dtype=np.float64)
        start_time = time.perf_counter()

        for it in range(self.max_iters):
            if it > 0:
                current_fitness = self._evaluate(positions)

            improve_mask = current_fitness < p_best_fit
            p_best_fit[improve_mask] = current_fitness[improve_mask]
            p_best_pos[improve_mask] = positions[improve_mask]

            min_idx = int(np.argmin(p_best_fit))
            if p_best_fit[min_idx] < g_best_fit:
                g_best_fit = float(p_best_fit[min_idx])
                g_best_pos = np.copy(p_best_pos[min_idx])

            convergence_curve[it] = g_best_fit

            w = self.w_max - (self.w_max - self.w_min) * (it / self.max_iters)

            r1 = self.rng.random((self.n_agents, self.dim))
            r2 = self.rng.random((self.n_agents, self.dim))

            cognitive = self.c1 * r1 * (p_best_pos - positions)
            social = self.c2 * r2 * (g_best_pos - positions)

            velocities = (w * velocities) + cognitive + social
            velocities = np.clip(velocities, -v_max, v_max)

            positions = positions + velocities
            positions = np.clip(positions, low, high)

        exec_time = time.perf_counter() - start_time

        return {
            "g_best_pos": g_best_pos,
            "g_best_fit": float(g_best_fit),
            "convergence_curve": convergence_curve,
            "exec_time_ms": exec_time * 1000.0,
            "total_aborts": 0,
            "total_evals": int(self._counter.count),
        }
