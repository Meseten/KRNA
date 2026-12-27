"""Minimal SKROA quickstart example."""
from __future__ import annotations

import numpy as np

from krna import SKROA


def rosenbrock(x: np.ndarray) -> np.ndarray:
    arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
    value = np.sum(100.0 * (arr[:, 1:] - arr[:, :-1] ** 2) ** 2 + (arr[:, :-1] - 1.0) ** 2, axis=1)
    return value[0] if np.asarray(x).ndim == 1 else value

optimizer = SKROA(
    evaluator=rosenbrock,
    bounds=(-5.0, 10.0),
    dim=5,
    n_agents=30,
    max_iters=150,
    seed=42,
)
result = optimizer.optimize()
print("best fitness:", result["g_best_fit"])
print("best position:", result["g_best_pos"])
print("evaluations:", result["total_evals"])
