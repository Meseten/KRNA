"""
KRNA / SKROA Core Algorithm Engine
==============================================================================
Implements the Sympodial Kawayan Rhizome Optimization Algorithm (SKROA).

The optimizer is a gradient-free, biphasic swarm method for box-constrained
minimization of black-box functions ``f: R^D -> R``. It combines:

* Rhizome Creep — decaying Lévy-flight exploration (Mantegna's algorithm).
* Vertical Shoot — bounds-aware finite-difference gradients adapted with
  Adam-style momentum and per-coordinate scaling, added to the swarm velocity.
* Rhizome Network — per-agent best memory and global-best social attraction
  with decaying inertia (standard particle-swarm dynamics).
* Sympodial Clamping — bounded pairwise repulsion of crowded agents.
* Culm-Abortion — scale-invariant stagnation pruning and respawning.

All stochastic draws use one seeded :class:`numpy.random.Generator`, so runs
with the same seed and configuration are bit-identical. Every candidate point
handed to the evaluator stays inside the declared box bounds.
"""

from __future__ import annotations

import math
import time

import numpy as np

from krna._validation import (
    CountingEvaluator,
    validate_non_negative,
    validate_positive_int,
    validate_search_config,
    validate_seed,
)
from krna.gradient import bounds_aware_gradient
from krna.operators import (
    apply_culm_abortion,
    apply_sympodial_clamping,
    levy_flight_step,
)
from krna.types import Bounds, Evaluator, OptimizationResult


class SKROA:
    """Sympodial Kawayan Rhizome Optimization Algorithm (SKROA).

    Args:
        evaluator: Callable mapping an ``(N, D)`` position matrix to an
            ``(N,)`` array of fitness values to minimize.
        bounds: Inclusive ``(low, high)`` search bounds shared by all
            dimensions.
        dim: Number of decision variables (``>= 1``).
        n_agents: Swarm size (``>= 1``).
        max_iters: Iteration budget (``>= 1``).
        delta_threshold: Fitness cutoff for the exploit state. ``None`` uses a
            per-iteration quantile that grows from 25% to 75% exploiting.
        tau_stagnation: Relative per-step improvement that counts as progress
            during Culm-Abortion tracking.
        max_stagnation_steps: Consecutive stalled steps tolerated before a
            Culm-Abortion respawns the agent.
        epsilon_clamp: Repulsion distance for Sympodial Clamping, relative to
            the domain span.
        gamma_lr: Initial gradient-step learning rate, relative to the domain
            span.
        sigma_jitter: Gaussian jitter scale on gradient steps, relative to the
            domain span.
        levy_scale: Initial Lévy-flight step scale, relative to the domain
            span.
        levy_beta: Lévy-flight stability parameter in ``(0, 2]``.
        inertia_max: Initial velocity inertia weight.
        inertia_min: Final velocity inertia weight.
        cognitive_weight: Pull toward each agent's personal best.
        social_weight: Pull toward the global best.
        max_exploit_fraction: Maximum share of the swarm in the exploit state
            per iteration. Caps gradient-probe cost when the adaptive quantile
            or a fixed ``delta_threshold`` selects more agents.
        seed: Seed for the NumPy random generator.
        use_biphasic: Enable the biphasic state split (ablation toggle).
        use_clamping: Enable Sympodial Clamping (ablation toggle).
        use_culm_abortion: Enable Culm-Abortion (ablation toggle).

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
        delta_threshold: float | None = None,
        tau_stagnation: float = 1e-4,
        max_stagnation_steps: int = 10,
        epsilon_clamp: float = 1e-2,
        gamma_lr: float = 0.05,
        sigma_jitter: float = 1e-4,
        levy_scale: float = 0.01,
        levy_beta: float = 1.5,
        inertia_max: float = 0.9,
        inertia_min: float = 0.4,
        cognitive_weight: float = 1.5,
        social_weight: float = 1.5,
        max_exploit_fraction: float = 0.1,
        seed: int | None = 42,
        use_biphasic: bool = True,
        use_clamping: bool = True,
        use_culm_abortion: bool = True,
    ) -> None:
        validated_bounds, validated_dim, validated_agents, validated_iters = (
            validate_search_config(bounds, dim, n_agents, max_iters)
        )

        self.bounds: Bounds = validated_bounds
        self.dim: int = validated_dim
        self.n_agents: int = validated_agents
        self.max_iters: int = validated_iters

        # Ablation switches: disable individual operators to measure their
        # contribution (see execute_ablation_suite in krna.benchmarks).
        self.use_biphasic = bool(use_biphasic)
        self.use_clamping = bool(use_clamping)
        self.use_culm_abortion = bool(use_culm_abortion)

        if delta_threshold is not None:
            delta_threshold = float(delta_threshold)
            if not np.isfinite(delta_threshold):
                raise ValueError(
                    f"delta_threshold must be finite or None, got {delta_threshold!r}"
                )
        self.delta_threshold = delta_threshold
        self.tau_stagnation = validate_non_negative("tau_stagnation", tau_stagnation)
        self.max_stagnation_steps = validate_positive_int(
            "max_stagnation_steps", max_stagnation_steps
        )
        self.epsilon_clamp = validate_non_negative("epsilon_clamp", epsilon_clamp)
        self.gamma_lr = validate_non_negative("gamma_lr", gamma_lr)
        self.sigma_jitter = validate_non_negative("sigma_jitter", sigma_jitter)
        self.levy_scale = validate_non_negative("levy_scale", levy_scale)
        levy_beta = float(levy_beta)
        if not math.isfinite(levy_beta) or not 0.0 < levy_beta <= 2.0:
            raise ValueError(f"levy_beta must be in (0, 2], got {levy_beta!r}")
        self.levy_beta = levy_beta
        self.inertia_max = validate_non_negative("inertia_max", inertia_max)
        self.inertia_min = validate_non_negative("inertia_min", inertia_min)
        if self.inertia_min > self.inertia_max:
            raise ValueError(
                f"inertia_min must be <= inertia_max, got {self.inertia_min} and "
                f"{self.inertia_max}"
            )
        self.cognitive_weight = validate_non_negative(
            "cognitive_weight", cognitive_weight
        )
        self.social_weight = validate_non_negative("social_weight", social_weight)
        max_exploit_fraction = float(max_exploit_fraction)
        if (
            not math.isfinite(max_exploit_fraction)
            or not 0.0 < max_exploit_fraction <= 1.0
        ):
            raise ValueError(
                "max_exploit_fraction must be in (0, 1], "
                f"got {max_exploit_fraction!r}"
            )
        self.max_exploit_fraction = max_exploit_fraction

        self.rng = np.random.default_rng(validate_seed(seed))

        # Evaluation counter: wraps the evaluator so every batch call — main
        # swarm evaluations and gradient probes alike — is counted. Exposed in
        # optimize()'s result as "total_evals" for budget-matched comparisons.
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

    def _compute_vectorized_gradient(
        self,
        positions: np.ndarray,
        base_fitness: np.ndarray,
        h: float | None = None,
    ) -> np.ndarray:
        """Return the bounds-aware finite-difference gradient for N agents.

        Args:
            positions: Agent coordinates of shape ``(N1, D)``.
            base_fitness: Fitness at ``positions`` of shape ``(N1,)``.
            h: Finite-difference step. Defaults to ``1e-5`` times the domain
                span.

        Returns:
            Gradient estimates of shape ``(N1, D)``.
        """
        if h is None:
            h = 1e-5 * (self.bounds[1] - self.bounds[0])
        low, high = self.bounds
        return bounds_aware_gradient(
            self.evaluator, positions, base_fitness, low, high, h
        )

    def optimize(self) -> OptimizationResult:
        """Run the SKROA optimization loop.

        Returns:
            Dictionary with the best position and fitness, the per-iteration
            convergence curve, elapsed milliseconds, total Culm-Abortion
            respawns, and total evaluator calls.
        """
        low, high = self.bounds
        domain_span = high - low
        v_max = 0.1 * domain_span  # Global velocity clamp to prevent explosion

        self._counter.reset()
        positions = self.rng.uniform(low, high, size=(self.n_agents, self.dim))
        velocities = self.rng.uniform(
            -v_max, v_max, size=(self.n_agents, self.dim)
        )
        states = np.zeros(self.n_agents, dtype=int)
        stagnation_counters = np.zeros(self.n_agents, dtype=int)

        # Per-agent Adam moments and step counters for the Vertical Shoot phase.
        adam_m = np.zeros((self.n_agents, self.dim), dtype=np.float64)
        adam_v = np.zeros((self.n_agents, self.dim), dtype=np.float64)
        adam_t = np.zeros(self.n_agents, dtype=np.int64)
        beta1, beta2, adam_eps = 0.9, 0.999, 1e-8

        current_fitness = self._evaluate(positions)
        previous_fitness = np.copy(current_fitness)

        p_best_pos = positions.copy()
        p_best_fit = current_fitness.copy()

        best_idx = int(np.argmin(current_fitness))
        g_best_pos = positions[best_idx].copy()
        g_best_fit = float(current_fitness[best_idx])

        convergence_curve = np.zeros(self.max_iters, dtype=np.float64)
        abort_counts = 0
        start_time = time.perf_counter()
        denom_iters = max(1, self.max_iters - 1)

        for it in range(self.max_iters):
            progress = it / denom_iters

            # 1. Biphasic state transition. With no fixed threshold, the
            # exploit fraction grows from 25% to 75% across the budget.
            if self.use_biphasic:
                if self.delta_threshold is not None:
                    current_threshold = self.delta_threshold
                else:
                    exploit_fraction = 0.25 + 0.5 * progress
                    current_threshold = float(
                        np.quantile(current_fitness, exploit_fraction)
                    )
                states = np.where(current_fitness <= current_threshold, 1, 0)
                max_exploit = max(
                    1, round(self.n_agents * self.max_exploit_fraction)
                )
                if int(np.sum(states)) > max_exploit:
                    exploit_idx = np.argsort(current_fitness, kind="stable")[:max_exploit]
                    states = np.zeros(self.n_agents, dtype=int)
                    states[exploit_idx] = 1
            else:
                # Ablation: no split — the whole swarm explores (pure Lévy search)
                states = np.zeros(self.n_agents, dtype=int)

            # 2. Dynamic memory pruning (Culm-Abortion)
            if self.use_culm_abortion:
                positions, states, stagnation_counters, aborted_mask = (
                    apply_culm_abortion(
                        positions=positions,
                        current_fitness=current_fitness,
                        previous_fitness=previous_fitness,
                        states=states,
                        stagnation_counters=stagnation_counters,
                        global_best_position=g_best_pos,
                        tau_stagnation=self.tau_stagnation,
                        max_stagnation_steps=self.max_stagnation_steps,
                        bounds=self.bounds,
                        rng=self.rng,
                    )
                )
                num_aborted = int(np.sum(aborted_mask))
                abort_counts += num_aborted
                if num_aborted > 0:
                    velocities[aborted_mask] = 0.0
                    adam_m[aborted_mask] = 0.0
                    adam_v[aborted_mask] = 0.0
                    adam_t[aborted_mask] = 0

            # 3. Rhizome Network dynamics: decaying inertia with personal-best
            # and global-best attraction.
            w = self.inertia_max - (self.inertia_max - self.inertia_min) * progress
            r1 = self.rng.random((self.n_agents, self.dim))
            r2 = self.rng.random((self.n_agents, self.dim))
            velocity_new = (
                w * velocities
                + self.cognitive_weight * r1 * (p_best_pos - positions)
                + self.social_weight * r2 * (g_best_pos - positions)
            )

            # 4. State 0: Rhizome Creep (decaying Lévy-flight exploration)
            s0_mask = states == 0
            if np.any(s0_mask):
                n0 = int(np.sum(s0_mask))
                l_scale = self.levy_scale * domain_span * (1.0 - 0.8 * progress)
                levy = levy_flight_step(
                    shape=(n0, self.dim),
                    beta=self.levy_beta,
                    scale=l_scale,
                    rng=self.rng,
                )
                velocity_new[s0_mask] += levy
                # Exploration resets exploitation momentum for those agents.
                adam_m[s0_mask] = 0.0
                adam_v[s0_mask] = 0.0
                adam_t[s0_mask] = 0

            # 5. State 1: Vertical Shoot (Adam-scaled gradient descent)
            s1_mask = states == 1
            if np.any(s1_mask):
                x_s1 = positions[s1_mask]
                f_s1 = current_fitness[s1_mask]

                grad = self._compute_vectorized_gradient(x_s1, f_s1)

                adam_t[s1_mask] += 1
                t_s1 = adam_t[s1_mask][:, np.newaxis].astype(np.float64)
                m_prev = adam_m[s1_mask]
                v_prev = adam_v[s1_mask]
                m_new = beta1 * m_prev + (1.0 - beta1) * grad
                v_new = beta2 * v_prev + (1.0 - beta2) * grad**2
                adam_m[s1_mask] = m_new
                adam_v[s1_mask] = v_new
                m_hat = m_new / (1.0 - beta1**t_s1)
                v_hat = v_new / (1.0 - beta2**t_s1)

                direction = m_hat / (np.sqrt(v_hat) + adam_eps)
                lr_t = self.gamma_lr * domain_span * (1.0 - progress) ** 2
                velocity_new[s1_mask] -= lr_t * direction

                jitter_scale = self.sigma_jitter * domain_span * (1.0 - progress)
                jitter = self.rng.normal(0.0, jitter_scale, size=x_s1.shape)
                velocity_new[s1_mask] += jitter

            # Clamp velocity, build trial positions, enforce bounds.
            velocity_new = np.clip(velocity_new, -v_max, v_max)
            trial_positions = np.clip(positions + velocity_new, low, high)

            # 6. Sympodial Clamping (anti-collision repulsion, span-relative)
            if self.use_clamping:
                trial_positions = apply_sympodial_clamping(
                    positions=trial_positions,
                    fitness=current_fitness,
                    epsilon_clamp=self.epsilon_clamp * domain_span,
                    bounds=self.bounds,
                )
            trial_positions = np.clip(trial_positions, low, high)

            # 7. Evaluate, update personal/global bests and convergence record.
            previous_fitness = np.copy(current_fitness)
            current_fitness = self._evaluate(trial_positions)
            positions = trial_positions
            velocities = velocity_new

            improve = current_fitness < p_best_fit
            p_best_fit[improve] = current_fitness[improve]
            p_best_pos[improve] = positions[improve]

            best_idx = int(np.argmin(current_fitness))
            if current_fitness[best_idx] < g_best_fit:
                g_best_fit = float(current_fitness[best_idx])
                g_best_pos = positions[best_idx].copy()
            convergence_curve[it] = g_best_fit

        exec_time = time.perf_counter() - start_time

        return {
            "g_best_pos": g_best_pos,
            "g_best_fit": float(g_best_fit),
            "convergence_curve": convergence_curve,
            "exec_time_ms": exec_time * 1000.0,
            "total_aborts": int(abort_counts),
            "total_evals": int(self._counter.count),
        }
