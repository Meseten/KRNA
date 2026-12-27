# KRNA / SKROA

SKROA is the Kawayan Rhizome Network Algorithm: a hybrid metaheuristic that
combines PSO-style swarm memory, Adam-scaled gradient steps, Laplacian/Lévy
exploration, and three diversity operators (biphasic split, Sympodial
Clamping, Culm-Abortion).

## Install

```bash
pip install krna
```

For plotting, benchmarks, and ML tuning:

```bash
pip install "krna[bench,ml]"
```

## Minimal example

```python
import numpy as np
from krna import SKROA

def sphere(x: np.ndarray) -> np.ndarray:
    arr = np.atleast_2d(x)
    return np.sum(arr ** 2, axis=1)

opt = SKROA(
    evaluator=sphere,
    bounds=(-5.0, 5.0),
    dim=10,
    n_agents=50,
    max_iters=500,
    seed=42,
)
result = opt.optimize()
print(result["g_best_fit"], result["total_evals"])
```

See [Quickstart](quickstart.md), [Algorithm](algorithm.md), and
[Benchmarks](benchmarks.md). Full project documentation lives in the
[GitHub README](https://github.com/Meseten/KRNA#readme).
