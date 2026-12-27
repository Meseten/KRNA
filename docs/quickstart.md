# Quickstart

## Single-objective optimization

```python
import numpy as np
from krna import SKROA

def rastrigin(x: np.ndarray) -> np.ndarray:
    arr = np.atleast_2d(x)
    return 10 * arr.shape[1] + np.sum(
        arr**2 - 10 * np.cos(2 * np.pi * arr), axis=1
    )

opt = SKROA(
    evaluator=rastrigin,
    bounds=(-5.12, 5.12),
    dim=10,
    n_agents=50,
    max_iters=500,
    seed=42,
)
res = opt.optimize()
print(res["g_best_fit"])
```

## Multi-objective optimization

```python
from krna import MOSKROA
from krna.mo_benchmarks import zdt1

opt = MOSKROA(
    evaluator=zdt1,
    bounds=(0.0, 1.0),
    dim=10,
    n_agents=50,
    max_iters=100,
    seed=42,
)
res = opt.optimize()
print(res["archive_size"], res["hypervolume"])
```

## Hyperparameter tuning

```python
from sklearn.datasets import load_breast_cancer
from sklearn.svm import SVC
from krna.ml_tuning import SKROAMLTuner

X, y = load_breast_cancer(return_X_y=True)
space = {
    "C": {"type": "log_float", "min": 1e-2, "max": 1e3},
    "gamma": {"type": "log_float", "min": 1e-4, "max": 1e1},
    "kernel": {"type": "categorical", "values": ["linear", "rbf"]},
}
tuner = SKROAMLTuner(
    model_class=SVC,
    param_space=space,
    X=X,
    y=y,
    n_agents=12,
    max_iters=4,
    cv_folds=3,
    seed=42,
)
res = tuner.tune()
print(res["best_accuracy_percent"], res["best_hyperparams"])
```

More runnable scripts are in [`examples/`](https://github.com/Meseten/KRNA/tree/main/examples).

## Command line

```bash
krna benchmark --trials 30
krna ablation --trials 30
krna sensitivity
krna mo-benchmark
krna tune
```
