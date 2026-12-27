"""Public typing contracts for KRNA.

This module defines the callable aliases and result shapes shared by every
optimizer in the package. The result dictionaries are :class:`TypedDict`
subclasses, so they are plain ``dict`` objects at runtime and can be checked
statically with mypy or pyright.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NotRequired, TypedDict

import numpy as np

#: Objective callable: maps an ``(N, D)`` matrix of candidate positions to an
#: ``(N,)`` vector of scalar fitness values (single-objective) or an
#: ``(N, M)`` matrix of objective values (multi-objective).
Evaluator = Callable[[np.ndarray], np.ndarray]

#: Inclusive ``(low, high)`` search bounds shared by every dimension.
Bounds = tuple[float, float]


class OptimizationResult(TypedDict):
    """Result returned by :meth:`krna.SKROA.optimize` and :meth:`krna.PSO.optimize`."""

    g_best_pos: np.ndarray
    g_best_fit: float
    convergence_curve: np.ndarray
    exec_time_ms: float
    total_aborts: int
    total_evals: int


class MultiObjectiveResult(TypedDict):
    """Result returned by :meth:`krna.MOSKROA.optimize`."""

    pareto_front_positions: np.ndarray
    pareto_front_fitness: np.ndarray
    exec_time_ms: float
    archive_size: int
    total_evals: int


class MLTuningResult(TypedDict):
    """Result returned by :meth:`krna.ml_tuning.SKROAMLTuner.tune`.

    ``best_score`` is the best mean cross-validation score in ``score_metric``
    (``"accuracy"`` for classification, ``"r2"`` for regression).
    ``best_accuracy_percent`` is present only for classification.
    ``best_estimator`` is refit on the full data set.
    """

    best_hyperparams: dict[str, Any]
    best_score: float
    score_metric: str
    best_accuracy_percent: NotRequired[float]
    convergence_curve_error: np.ndarray
    total_aborts: int
    exec_time_sec: float
    best_estimator: Any
