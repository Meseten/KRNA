"""KRNA / MO-SKROA Engine
==============================================================================
Multi-Objective Sympodial Kawayan Rhizome Optimization Algorithm.

Maintains an external archive of non-dominated solutions to map the Pareto
front. All stochastic draws use one seeded :class:`numpy.random.Generator`.
"""

from __future__ import annotations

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
from krna.operators import apply_sympodial_clamping, levy_flight_step
from krna.types import Bounds, Evaluator, MultiObjectiveResult


def get_non_dominated_mask(fitness_matrix: np.ndarray) -> np.ndarray:
    """Return a boolean mask of non-dominated rows (minimization).

    Solution ``A`` dominates ``B`` if ``A <= B`` in all objectives and
    ``A < B`` in at least one. Time complexity is ``O(N^2 M)`` for an
    ``(N, M)`` matrix.

    Args:
        fitness_matrix: Objective matrix of shape ``(N, M)``.

    Returns:
        Boolean array of shape ``(N,)`` that is ``True`` for non-dominated
        solutions.

    Raises:
        ValueError: If ``fitness_matrix`` is not 2D or contains non-finite
            values.
    """
    matrix = np.asarray(fitness_matrix, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(
            f"fitness_matrix must be 2D with shape (N, M), got {matrix.shape}"
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError("fitness_matrix must contain only finite values")
    n_samples = matrix.shape[0]
    is_dominated = np.zeros(n_samples, dtype=bool)

    for i in range(n_samples):
        diff = matrix - matrix[i]
        better_or_equal = np.all(diff <= 0, axis=1)
        strictly_better = np.any(diff < 0, axis=1)
        if np.any(better_or_equal & strictly_better):
            is_dominated[i] = True

    return ~is_dominated


def crowding_distances(fitness_matrix: np.ndarray) -> np.ndarray:
    """Compute NSGA-II style crowding distances for an ``(N, M)`` matrix.

    Boundary solutions in each objective receive ``inf``. Larger values mean
    the solution sits in a sparser region of objective space.

    Raises:
        ValueError: If ``fitness_matrix`` is not 2D or is empty.
    """
    matrix = np.asarray(fitness_matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        raise ValueError(
            f"fitness_matrix must be non-empty 2D (N, M), got {matrix.shape}"
        )
    n_samples, n_objectives = matrix.shape
    distances = np.zeros(n_samples, dtype=np.float64)
    if n_samples <= 2:
        distances[:] = np.inf
        return distances

    for obj in range(n_objectives):
        order = np.argsort(matrix[:, obj], kind="stable")
        values = matrix[order, obj]
        span = values[-1] - values[0]
        distances[order[0]] = np.inf
        distances[order[-1]] = np.inf
        if span <= 0.0:
            continue
        distances[order[1:-1]] += (
            values[2:] - values[:-2]
        ) / span
    return distances


class Archive:
    """External storage for the Pareto-optimal set.

    Duplicate objective vectors are removed automatically. When
    ``max_size`` is set, excess solutions are pruned by lowest crowding
    distance.

    Args:
        max_size: Optional maximum number of archived solutions.

    Raises:
        ValueError: If ``max_size`` is not a positive integer or None.
    """

    def __init__(self, max_size: int | None = None) -> None:
        if max_size is not None:
            max_size = validate_positive_int("max_size", max_size)
        self.max_size = max_size
        self.positions: np.ndarray | None = None
        self.fitness: np.ndarray | None = None

    def reset(self) -> None:
        """Discard all stored solutions."""
        self.positions = None
        self.fitness = None

    def update(self, new_positions: np.ndarray, new_fitness: np.ndarray) -> None:
        """Add candidate solutions and keep only non-dominated rows.

        Args:
            new_positions: Decision vectors of shape ``(N, D)`` (or ``(D,)``).
            new_fitness: Objective vectors of shape ``(N, M)`` (or ``(M,)``).

        Raises:
            ValueError: If positions and fitness row counts or dimensions do
                not match, or values are non-finite.
        """
        candidates_pos = np.atleast_2d(np.asarray(new_positions, dtype=np.float64))
        candidates_fit = np.atleast_2d(np.asarray(new_fitness, dtype=np.float64))
        if candidates_pos.shape[0] != candidates_fit.shape[0]:
            raise ValueError(
                "new_positions and new_fitness must have the same number of rows, "
                f"got {candidates_pos.shape[0]} and {candidates_fit.shape[0]}"
            )
        if not np.all(np.isfinite(candidates_fit)):
            raise ValueError("new_fitness must contain only finite values")

        if self.positions is None or self.fitness is None:
            self.positions = np.copy(candidates_pos)
            self.fitness = np.copy(candidates_fit)
        else:
            if candidates_pos.shape[1] != self.positions.shape[1]:
                raise ValueError(
                    f"Position dimension mismatch: expected {self.positions.shape[1]}, "
                    f"got {candidates_pos.shape[1]}"
                )
            if candidates_fit.shape[1] != self.fitness.shape[1]:
                raise ValueError(
                    f"Objective count mismatch: expected {self.fitness.shape[1]}, "
                    f"got {candidates_fit.shape[1]}"
                )
            self.positions = np.vstack((self.positions, candidates_pos))
            self.fitness = np.vstack((self.fitness, candidates_fit))

        # Remove duplicate objective vectors (keep the first occurrence).
        if self.fitness is not None and self.fitness.shape[0] > 1:
            _, unique_idx = np.unique(self.fitness, axis=0, return_index=True)
            unique_idx.sort()
            self.fitness = self.fitness[unique_idx]
            self.positions = self.positions[unique_idx]

        # Filter down to only non-dominated solutions
        nd_mask = get_non_dominated_mask(self.fitness)
        self.positions = self.positions[nd_mask]
        self.fitness = self.fitness[nd_mask]

        # Optional crowding-distance archive truncation.
        if self.max_size is not None and self.positions.shape[0] > self.max_size:
            crowd = crowding_distances(self.fitness)
            keep = np.sort(np.argsort(-crowd, kind="stable")[: self.max_size])
            self.positions = self.positions[keep]
            self.fitness = self.fitness[keep]


class MOSKROA:
    """Multi-Objective SKROA (MO-SKROA).

    Uses random weighted-sum scalarization (half positive weights, half signed
    weights) so agents can reach convex and non-convex parts of the Pareto
    front, symmetric distance-based Sympodial Clamping for diversity, and a
    bounded or unbounded non-dominated archive with duplicate removal.

    Args:
        evaluator: Callable mapping an ``(N, D)`` position matrix to an
            ``(N, M)`` matrix of objective values to minimize.
        bounds: Inclusive ``(low, high)`` search bounds shared by all
            dimensions.
        dim: Number of decision variables (``>= 1``).
        n_objectives: Number of objectives ``M`` (``>= 2``).
        n_agents: Swarm size (``>= 1``).
        max_iters: Iteration budget (``>= 1``).
        epsilon_clamp: Repulsion distance relative to the domain span.
        gamma_lr: Gradient-step learning rate relative to the domain span.
        levy_scale: Lévy-flight step scale relative to the domain span.
        max_archive_size: Optional cap on archive size (crowding pruning).
        seed: Seed for the NumPy random generator.
        use_clamping: Enable symmetric Sympodial Clamping (ablation toggle).
        use_gradient: Enable gradient descent for non-dominated agents
            (ablation toggle; when off, the whole swarm explores).

    Raises:
        TypeError: If ``evaluator`` is not callable.
        ValueError: If any setting is outside its documented range.
    """

    def __init__(
        self,
        evaluator: Evaluator,
        bounds: Bounds,
        dim: int,
        n_objectives: int = 2,
        n_agents: int = 100,
        max_iters: int = 200,
        epsilon_clamp: float = 0.05,
        gamma_lr: float = 0.05,
        levy_scale: float = 0.02,
        max_archive_size: int | None = None,
        seed: int | None = 42,
        use_clamping: bool = True,
        use_gradient: bool = True,
    ) -> None:
        validated_bounds, validated_dim, validated_agents, validated_iters = (
            validate_search_config(bounds, dim, n_agents, max_iters)
        )
        self.bounds: Bounds = validated_bounds
        self.dim: int = validated_dim
        self.n_agents: int = validated_agents
        self.max_iters: int = validated_iters
        self.n_objectives: int = validate_positive_int(
            "n_objectives", n_objectives, minimum=2
        )

        self.epsilon_clamp = validate_non_negative("epsilon_clamp", epsilon_clamp)
        self.gamma_lr = validate_non_negative("gamma_lr", gamma_lr)
        self.levy_scale = validate_non_negative("levy_scale", levy_scale)

        self.use_clamping = bool(use_clamping)
        self.use_gradient = bool(use_gradient)

        self.rng = np.random.default_rng(validate_seed(seed))
        self._counter = CountingEvaluator(evaluator)
        self.evaluator = self._counter
        self.archive = Archive(max_size=max_archive_size)

    def _evaluate(self, positions: np.ndarray) -> np.ndarray:
        """Evaluate one batch of positions and enforce the output shape contract."""
        fitness = np.asarray(self.evaluator(positions), dtype=np.float64)
        expected = (positions.shape[0], self.n_objectives)
        if fitness.shape != expected:
            raise ValueError(
                f"Evaluator must map ({positions.shape[0]}, {self.dim}) positions "
                f"to shape {expected} objective values; got shape {fitness.shape}"
            )
        if not np.all(np.isfinite(fitness)):
            raise ValueError("Evaluator returned non-finite objective values")
        return fitness

    def _compute_scalarized_gradient(
        self,
        positions: np.ndarray,
        base_fitness: np.ndarray,
        h: float | None = None,
    ) -> np.ndarray:
        """Compute bounds-aware gradients of randomly scalarized objectives.

        Each agent receives fresh random weights: half get positive weights
        summing to 1 (smooth convex-front search), half get signed L1-normalized
        weights (reach non-convex / unsupported front regions). Signed weights
        let the weighted-sum descent move outside the convex hull of the front.

        Args:
            positions: Agent coordinates of shape ``(N1, D)``.
            base_fitness: Objective values at ``positions`` of shape
                ``(N1, M)``.
            h: Finite-difference step. Defaults to ``1e-5`` times the domain
                span.

        Returns:
            Scalarized gradient estimates of shape ``(N1, D)``.
        """
        n1, d = positions.shape
        if h is None:
            h = 1e-5 * (self.bounds[1] - self.bounds[0])

        raw = self.rng.random((n1, self.n_objectives))
        use_signed = self.rng.random((n1, 1)) < 0.5
        weights = np.where(use_signed, raw - 0.5, raw)
        weights /= np.maximum(
            np.sum(np.abs(weights), axis=1, keepdims=True), 1e-12
        )

        # The shared kernel evaluates one flat (n1*d, D) batch in agent-major
        # row order, so each agent's weight row is repeated d times.
        flat_weights = np.repeat(weights, d, axis=0)

        def scalarized_evaluator(X: np.ndarray) -> np.ndarray:
            F = self._evaluate(X)
            return np.sum(F * flat_weights, axis=1)

        scalar_base = np.sum(
            np.asarray(base_fitness, dtype=np.float64) * weights, axis=1
        )

        low, high = self.bounds
        return bounds_aware_gradient(
            scalarized_evaluator, positions, scalar_base, low, high, h
        )

    def optimize(self) -> MultiObjectiveResult:
        """Run the MO-SKROA optimization loop.

        Returns:
            Dictionary with the sorted Pareto-front positions and objective
            values, elapsed milliseconds, archive size, and total evaluator
            calls.
        """
        low, high = self.bounds
        domain_span = high - low
        v_max = 0.1 * domain_span
        max_exploit = max(1, self.n_agents // 2)

        self._counter.reset()
        self.archive.reset()
        positions = self.rng.uniform(low, high, size=(self.n_agents, self.dim))

        start_time = time.perf_counter()

        for _ in range(self.max_iters):
            current_fitness = self._evaluate(positions)

            # 1. Update Pareto archive
            self.archive.update(positions, current_fitness)

            # 2. Biphasic state determination: non-dominated agents exploit,
            # capped at half the swarm so exploration never disappears.
            states = np.zeros(self.n_agents, dtype=int)
            if self.use_gradient:
                nd_indices = np.flatnonzero(get_non_dominated_mask(current_fitness))
                if nd_indices.size > max_exploit:
                    crowd = crowding_distances(current_fitness[nd_indices])
                    nd_indices = nd_indices[
                        np.argsort(-crowd, kind="stable")[:max_exploit]
                    ]
                states[nd_indices] = 1

            new_positions = np.copy(positions)

            # 3. State 0: Rhizome Creep (explore)
            s0_mask = states == 0
            if np.any(s0_mask):
                n0 = int(np.sum(s0_mask))
                step = levy_flight_step(
                    shape=(n0, self.dim),
                    scale=self.levy_scale * domain_span,
                    rng=self.rng,
                )
                new_positions[s0_mask] += step

            # 4. State 1: Vertical Shoot (weighted-sum scalarized gradient)
            s1_mask = states == 1
            if np.any(s1_mask):
                x_s1 = positions[s1_mask]
                f_s1 = current_fitness[s1_mask]

                grad = self._compute_scalarized_gradient(x_s1, f_s1)

                raw_step = self.gamma_lr * domain_span * grad
                clipped_step = np.clip(raw_step, -v_max, v_max)
                new_positions[s1_mask] -= clipped_step

            # 5. Symmetric Sympodial Clamping: both agents in a close pair are
            # pushed apart, with no index or fitness-rank bias.
            if self.use_clamping:
                positions = apply_sympodial_clamping(
                    positions=new_positions,
                    fitness=np.zeros(self.n_agents, dtype=np.float64),
                    epsilon_clamp=self.epsilon_clamp * domain_span,
                    bounds=self.bounds,
                    symmetric=True,
                )
            else:
                positions = np.clip(new_positions, low, high)

        # Final update so the archive contains the final swarm.
        final_fitness = self._evaluate(positions)
        self.archive.update(positions, final_fitness)

        exec_time = time.perf_counter() - start_time

        if self.archive.positions is None or self.archive.fitness is None:
            raise RuntimeError("Archive is empty after optimization")
        sort_idx = np.argsort(self.archive.fitness[:, 0], kind="stable")

        return {
            "pareto_front_positions": self.archive.positions[sort_idx],
            "pareto_front_fitness": self.archive.fitness[sort_idx],
            "exec_time_ms": exec_time * 1000.0,
            "archive_size": len(self.archive.positions),
            "total_evals": int(self._counter.count),
        }
