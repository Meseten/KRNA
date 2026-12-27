"""Tune an RBF-SVM with SKROAMLTuner."""
from __future__ import annotations

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from krna.ml_tuning import SKROAMLTuner

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
mean = X_train.mean(axis=0)
std = X_train.std(axis=0) + 1e-8
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

space = {
    "C": {"type": "log_float", "min": 1e-2, "max": 1e3},
    "gamma": {"type": "log_float", "min": 1e-4, "max": 1e1},
    "kernel": {"type": "categorical", "values": ["linear", "rbf"]},
}

tuner = SKROAMLTuner(
    model_class=SVC,
    param_space=space,
    X=X_train,
    y=y_train,
    n_agents=12,
    max_iters=4,
    cv_folds=3,
    seed=42,
    n_jobs=1,
)
result = tuner.tune()
print("best CV accuracy:", result["best_accuracy_percent"])
print("best params:", result["best_hyperparams"])
print("test accuracy:", result["best_estimator"].score(X_test, y_test))
