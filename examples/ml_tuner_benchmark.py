"""Compare SKROAMLTuner with random search and grid search on a small SVM task."""
from __future__ import annotations

import time

from scipy.stats import loguniform
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
)
from sklearn.svm import SVC

from krna.ml_tuning import SKROAMLTuner

X, y = load_breast_cancer(return_X_y=True)
X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=101)

space = {
    "C": {"type": "log_float", "min": 1e-2, "max": 1e3},
    "gamma": {"type": "log_float", "min": 1e-4, "max": 1e1},
    "kernel": {"type": "categorical", "values": ["linear", "rbf"]},
}

t0 = time.time()
tuner = SKROAMLTuner(
    model_class=SVC,
    param_space=space,
    X=X,
    y=y,
    n_agents=8,
    max_iters=2,
    cv_folds=3,
    seed=101,
    n_jobs=1,
)
res = tuner.tune()
print(
    f"SKROA tuner : CV accuracy={res['best_accuracy_percent']:.2f}% "
    f"time={time.time() - t0:.2f}s params={res['best_hyperparams']}"
)

param_dist = {
    "C": loguniform(1e-2, 1e3),
    "gamma": loguniform(1e-4, 1e1),
    "kernel": ["linear", "rbf"],
}
t0 = time.time()
random_search = RandomizedSearchCV(
    SVC(), param_dist, n_iter=30, cv=cv, scoring="accuracy",
    random_state=101, n_jobs=1,
)
random_search.fit(X, y)
print(
    f"RandomSearch: CV accuracy={100 * random_search.best_score_:.2f}% "
    f"time={time.time() - t0:.2f}s params={random_search.best_params_}"
)

param_grid = {
    "C": [0.1, 1.0, 10.0, 100.0],
    "gamma": [1e-3, 1e-2, 0.1, 1.0],
    "kernel": ["linear", "rbf"],
}
t0 = time.time()
grid_search = GridSearchCV(SVC(), param_grid, cv=cv, scoring="accuracy", n_jobs=1)
grid_search.fit(X, y)
print(
    f"GridSearch  : CV accuracy={100 * grid_search.best_score_:.2f}% "
    f"time={time.time() - t0:.2f}s params={grid_search.best_params_}"
)
