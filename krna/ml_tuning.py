"""KRNA / SKROA Applied Machine Learning Tuner
==============================================================================
Bridges the continuous SKROA optimization engine with scikit-learn models.
Maps continuous ``[0, 1]`` coordinates to discrete, categorical, and
log-scaled hyperparameters to find the best model configuration.

Requires the optional ML dependencies: ``pip install "krna[ml]"``.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from krna._validation import validate_positive_int, validate_seed
from krna.skroa import SKROA
from krna.types import MLTuningResult

try:
    from joblib import Parallel, delayed
    from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
except ImportError as exc:  # pragma: no cover - optional dependency guard
    raise ImportError(
        "krna.ml_tuning requires scikit-learn and joblib. "
        "Install them with: pip install 'krna[ml]'"
    ) from exc

#: Fitness returned for invalid hyperparameter combinations. Valid errors are
#: at least 0 (classification error is at most 1; regression error is
#: ``1 - R2``, which can exceed 1), so the penalty is set far above any score a
#: working model produces.
INVALID_FITNESS = 1e6

#: Cross-validation scoring metric for each task.
_TASK_SCORING = {"classification": "accuracy", "regression": "r2"}


class HyperparameterMapper:
    """Translate SKROA's continuous ``[0, 1]`` space into ML hyperparameters.

    Supported parameter types are ``int``, ``float``, ``log_float`` (with
    finite ``min < max``) and ``categorical`` (with a non-empty ``values``
    list).

    Args:
        param_space: Mapping from hyperparameter name to its specification.

    Raises:
        ValueError: If the space is empty or any specification is invalid.
    """

    def __init__(self, param_space: dict[str, dict[str, Any]]) -> None:
        """Validate ``param_space`` and record the parameter order.

        Example::

            {
                'C': {'type': 'log_float', 'min': 1e-3, 'max': 1e3},
                'kernel': {'type': 'categorical', 'values': ['linear', 'rbf']},
                'degree': {'type': 'int', 'min': 2, 'max': 5},
            }
        """
        self.param_space = param_space
        self.keys = list(param_space.keys())
        self.dim = len(self.keys)

        if self.dim == 0:
            raise ValueError("param_space must define at least one hyperparameter")
        for key, space in param_space.items():
            ptype = space.get("type")
            if ptype in ("int", "float", "log_float"):
                if "min" not in space or "max" not in space:
                    raise ValueError(
                        f"Hyperparameter '{key}' needs both 'min' and 'max'"
                    )
                p_min, p_max = float(space["min"]), float(space["max"])
                if not (math.isfinite(p_min) and math.isfinite(p_max)) or not (
                    p_max > p_min
                ):
                    raise ValueError(f"Hyperparameter '{key}' needs finite min < max")
                if ptype == "log_float" and p_min <= 0.0:
                    raise ValueError(
                        f"Hyperparameter '{key}' is log_float and needs min > 0"
                    )
            elif ptype == "categorical":
                if not space.get("values"):
                    raise ValueError(
                        f"Categorical hyperparameter '{key}' needs a non-empty "
                        "'values' list"
                    )
            else:
                raise ValueError(f"Hyperparameter '{key}' has unknown type: {ptype!r}")

    def decode(self, vector: np.ndarray) -> dict[str, Any]:
        """Map one continuous vector in ``[0.0, 1.0]^D`` to a parameter dict.

        Args:
            vector: Continuous coordinates with at least ``self.dim`` entries.

        Returns:
            Decoded hyperparameter dictionary.

        Raises:
            ValueError: If ``vector`` is shorter than ``self.dim``.
        """
        params: dict[str, Any] = {}
        if len(vector) < self.dim:
            raise ValueError(
                f"Vector of length {len(vector)} cannot decode "
                f"{self.dim} hyperparameters"
            )
        for i, key in enumerate(self.keys):
            val = float(np.clip(vector[i], 0.0, 1.0))
            space = self.param_space[key]
            ptype = space["type"]

            if ptype == "int":
                p_min, p_max = space["min"], space["max"]
                params[key] = int(np.round(p_min + val * (p_max - p_min)))

            elif ptype == "float":
                p_min, p_max = space["min"], space["max"]
                params[key] = float(p_min + val * (p_max - p_min))

            elif ptype == "log_float":
                log_min, log_max = np.log10(space["min"]), np.log10(space["max"])
                log_val = log_min + val * (log_max - log_min)
                params[key] = float(10**log_val)

            elif ptype == "categorical":
                choices = space["values"]
                idx = int(np.floor(val * len(choices)))
                idx = min(idx, len(choices) - 1)
                params[key] = choices[idx]

            else:  # pragma: no cover - validated in __init__
                raise ValueError(f"Unknown parameter type: {ptype}")

        return params


class SKROAMLTuner:
    """Use SKROA to tune hyperparameters of a scikit-learn estimator.

    Args:
        model_class: Estimator class to build and cross-validate.
        param_space: Hyperparameter specification, see
            :class:`HyperparameterMapper`.
        X: Feature matrix of shape ``(n_samples, n_features)``.
        y: Target vector of shape ``(n_samples,)``.
        cv_folds: Number of cross-validation folds (``>= 2``); stratified for
            classification, shuffled `KFold` for regression.
        n_agents: Swarm size (``>= 1``).
        max_iters: Iteration budget (``>= 1``).
        n_jobs: Parallel worker count for cross-validation (``-1`` = all).
        seed: Seed for SKROA, CV splitting, and model randomness.
        task: ``"auto"``, ``"classification"``, or ``"regression"``.
            Classification scores cross-validation accuracy; regression
            scores the coefficient of determination (R2).
        skroa_kwargs: Extra SKROA settings (core keys are reserved).
        verbose: Print a short run summary.

    Raises:
        ValueError: If the data, space, or settings are invalid.
    """

    def __init__(
        self,
        model_class: Callable[..., Any],
        param_space: dict[str, dict[str, Any]],
        X: np.ndarray,
        y: np.ndarray,
        cv_folds: int = 3,
        n_agents: int = 20,
        max_iters: int = 30,
        n_jobs: int = -1,
        seed: int | None = 42,
        task: str = "auto",
        skroa_kwargs: dict[str, Any] | None = None,
        verbose: bool = False,
    ) -> None:
        if not callable(model_class):
            raise TypeError(
                f"model_class must be callable, got {type(model_class).__name__}"
            )
        self.model_class = model_class
        self.mapper = HyperparameterMapper(param_space)

        X_arr = np.asarray(X)
        y_arr = np.asarray(y)
        if X_arr.ndim != 2:
            raise ValueError(f"X must be 2D (n_samples, n_features), got {X_arr.shape}")
        if y_arr.ndim != 1:
            raise ValueError(f"y must be 1D (n_samples,), got {y_arr.shape}")
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(
                f"X and y must have the same number of samples, got "
                f"{X_arr.shape[0]} and {y_arr.shape[0]}"
            )
        self.X = X_arr
        self.y = y_arr

        cv_folds = validate_positive_int("cv_folds", cv_folds, minimum=2)
        if cv_folds > X_arr.shape[0]:
            raise ValueError(
                f"cv_folds ({cv_folds}) cannot exceed sample count ({X_arr.shape[0]})"
            )
        if task not in ("auto", "classification", "regression"):
            raise ValueError(
                f"task must be 'auto', 'classification', or 'regression', got {task!r}"
            )
        if task == "auto":
            n_unique = np.unique(y_arr).size
            is_classification = np.issubdtype(y_arr.dtype, np.integer) or (
                y_arr.size > 20 and n_unique <= 20 and n_unique < y_arr.size
            )
        else:
            is_classification = task == "classification"
        self.task = "classification" if is_classification else "regression"
        self.scoring = _TASK_SCORING[self.task]
        self.verbose = bool(verbose)
        self.seed = validate_seed(seed)
        if is_classification:
            self.cv = StratifiedKFold(
                n_splits=cv_folds, shuffle=True, random_state=self.seed
            )
        else:
            self.cv = KFold(n_splits=cv_folds, shuffle=True, random_state=self.seed)
        self.n_jobs = n_jobs

        engine_kwargs: dict[str, Any] = {
            "delta_threshold": None,
            "tau_stagnation": 1e-3,  # Abort if error does not improve by 0.1%
            "max_stagnation_steps": 3,
            "epsilon_clamp": 0.05,  # Keep agents 5% apart in coordinate space
        }
        for reserved in ("evaluator", "bounds", "dim", "n_agents", "max_iters"):
            if skroa_kwargs and reserved in skroa_kwargs:
                raise ValueError(
                    f"skroa_kwargs cannot override '{reserved}'; pass it explicitly"
                )
        if skroa_kwargs:
            engine_kwargs.update(skroa_kwargs)

        # SKROA searches the fixed [0.0, 1.0]^D coordinate box.
        self.skroa_engine = SKROA(
            evaluator=self._vectorized_cv_evaluator,
            bounds=(0.0, 1.0),
            dim=self.mapper.dim,
            n_agents=n_agents,
            max_iters=max_iters,
            seed=self.seed,
            **engine_kwargs,
        )

    def _evaluate_single(self, coords: np.ndarray) -> float:
        """Decode coordinates, cross-validate the model, return ``1 - score``.

        Uses accuracy for classification and R2 for regression, so lower
        fitness always means a better model in the task's own metric.
        """
        hyperparams = self.mapper.decode(coords)
        model = self._build_model(hyperparams)

        try:
            scores = cross_val_score(
                model, self.X, self.y, cv=self.cv, scoring=self.scoring, n_jobs=1
            )
            return float(1.0 - np.mean(scores))
        except Exception:  # noqa: BLE001 - any estimator failure is a penalty
            # Invalid hyperparameter combination: return a penalty far worse
            # than any valid score so it is never selected as best.
            return INVALID_FITNESS

    def _vectorized_cv_evaluator(self, positions: np.ndarray) -> np.ndarray:
        """Evaluate the ``N x D`` positions matrix in parallel."""
        arr = np.atleast_2d(positions)
        n_samples = arr.shape[0]

        fitness_list = Parallel(n_jobs=self.n_jobs)(
            delayed(self._evaluate_single)(arr[i]) for i in range(n_samples)
        )
        return np.array(fitness_list, dtype=np.float64)

    def _build_model(self, hyperparams: dict[str, Any]) -> Any:
        """Build the estimator, passing random_state when it is supported."""
        try:
            return self.model_class(**hyperparams, random_state=self.seed)
        except TypeError:
            # Estimator has no random_state parameter (e.g. KNeighborsRegressor).
            return self.model_class(**hyperparams)

    def tune(self) -> MLTuningResult:
        """Run the tuning process and return the best configuration.

        Also refits the best estimator on all data as ``best_estimator``.
        """
        if self.verbose:
            print("[INFO] Initiating SKROA ML Tuner...")
            print(f"  -> Model: {self.model_class.__name__}")
            print(f"  -> Task: {self.task}")
            print(f"  -> Hyperparameter Dimensions: {self.mapper.dim}")
            print(
                f"  -> Swarm Size: {self.skroa_engine.n_agents} | "
                f"Max Iters: {self.skroa_engine.max_iters}"
            )

        start_time = time.perf_counter()
        res = self.skroa_engine.optimize()
        exec_time = time.perf_counter() - start_time

        best_hyperparams = self.mapper.decode(res["g_best_pos"])
        best_score = 1.0 - res["g_best_fit"]

        best_estimator = self._build_model(best_hyperparams)
        best_estimator.fit(self.X, self.y)

        result: MLTuningResult = {
            "best_hyperparams": best_hyperparams,
            "best_score": float(best_score),
            "score_metric": self.scoring,
            "convergence_curve_error": res["convergence_curve"],
            "total_aborts": res["total_aborts"],
            "exec_time_sec": exec_time,
            "best_estimator": best_estimator,
        }
        if self.task == "classification":
            result["best_accuracy_percent"] = float(best_score * 100.0)
        return result


if __name__ == "__main__":
    from sklearn.datasets import load_breast_cancer
    from sklearn.svm import SVC

    print("[INFO] Loading Breast Cancer Dataset...")
    data = load_breast_cancer()
    X, y = data.data, data.target

    X_mean = np.mean(X, axis=0)
    X_std = np.std(X, axis=0)
    X = (X - X_mean) / (X_std + 1e-8)

    svm_param_space: dict[str, dict[str, Any]] = {
        "C": {"type": "log_float", "min": 1e-3, "max": 1e3},
        "gamma": {"type": "log_float", "min": 1e-4, "max": 1e1},
        "kernel": {"type": "categorical", "values": ["linear", "rbf", "sigmoid"]},
    }

    tuner = SKROAMLTuner(
        model_class=SVC,
        param_space=svm_param_space,
        X=X,
        y=y,
        cv_folds=5,
        n_agents=15,
        max_iters=20,
        n_jobs=-1,
        seed=101,
    )

    print("=" * 80)
    results = tuner.tune()

    print("=" * 80)
    print("[SUCCESS] SKROA Hyperparameter Optimization Complete!")
    print(f"  -> Best CV {results['score_metric']}: {results['best_score']:.4f}")
    if "best_accuracy_percent" in results:
        print(f"  -> Best Validation Accuracy: {results['best_accuracy_percent']:.2f}%")
    print(f"  -> Best Hyperparameters    : {results['best_hyperparams']}")
    print(f"  -> Memory Pruning (Aborts) : {results['total_aborts']} dead-end threads culled.")
    print(f"  -> Total Tuning Time       : {results['exec_time_sec']:.2f} seconds.")
